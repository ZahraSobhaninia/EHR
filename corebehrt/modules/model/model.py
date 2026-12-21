"""
Module: corebehrt_module

This module defines customized EHR-focused BERT models built on top of ModernBertModel:

- CorebehrtEncoder: replaces token embeddings with temporal EHR embeddings and causal encoder layers.
- CorebehrtForPretraining: extends the encoder for masked language model pretraining on EHR sequences.
- CorebehrtForFineTuning: extends the encoder for downstream classification/regression tasks on EHR data.
"""

import logging
from typing import Tuple
from corebehrt.modules.trainer.losses import FocalLoss
from corebehrt.modules.model.heads import FineTuneHead, MultiTaskHeadWithRelation
from corebehrt.functional.modeling import attention
import torch
import torch.nn as nn
from transformers import ModernBertModel
from transformers.models.modernbert.modeling_modernbert import ModernBertPredictionHead
import torch.nn.functional as F



from corebehrt.constants.data import (
    ABSPOS_FEAT,
    AGE_FEAT,
    ATTENTION_MASK,
    CONCEPT_FEAT,
    DEFAULT_VOCABULARY,
    PAD_TOKEN,
    SEGMENT_FEAT,
    TARGET,
)
from corebehrt.constants.model import (
    TIME2VEC_ABSPOS_SCALE,
    TIME2VEC_ABSPOS_SHIFT,
    TIME2VEC_AGE_SCALE,
    TIME2VEC_AGE_SHIFT,
)
from corebehrt.functional.modeling.attention import make_attention_causal
from corebehrt.modules.model.embeddings import EhrEmbeddings
from corebehrt.modules.model.heads import FineTuneHead

logger = logging.getLogger(__name__)


#What it does:
    #Takes medical data (concepts, age, time, etc.)
    #Converts them into embeddings (numbers the model understands)
    #Sends them into a transformer (ModernBERT)

#Inputs:
    #concept → medical codes (like diagnosis)
    #segment → visit grouping
    #age → patient age at each event
    #abspos → time position

class CorebehrtEncoder(ModernBertModel):
    """
    Encoder backbone for EHR data using ModernBert.

    Attributes:
        embeddings (EhrEmbeddings): custom embeddings for concepts, segments, age, and absolute position.
        layers (nn.ModuleList): list of causal encoder layers replacing standard BERT layers.
    """

    def __init__(self, config):
        super().__init__(config)
        # config.is_decoder = True
        # config.add_cross_attention = False
        self.embeddings = EhrEmbeddings(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            type_vocab_size=config.type_vocab_size,
            embedding_dropout=config.embedding_dropout,
            pad_token_id=config.pad_token_id,
            age_scale=getattr(config, "age_scale", TIME2VEC_AGE_SCALE),
            age_shift=getattr(config, "age_shift", TIME2VEC_AGE_SHIFT),
            abspos_scale=getattr(config, "abspos_scale", TIME2VEC_ABSPOS_SCALE),
            abspos_shift=getattr(config, "abspos_shift", TIME2VEC_ABSPOS_SHIFT),
        )
        self.is_causal = getattr(config, "is_causal", False)

    def forward(self, batch: dict, **kwargs):
        """
        Forward pass building embeddings and attention mask, then calling ModernBertModel.

        Args:
            batch (dict): must contain:
                - "concept": Tensor of token indices (B, L)
                - "segment": Tensor of segment IDs (B, L)
                - "age": Tensor of patient ages (B, L)
                - "abspos": Tensor of absolute position values (B, L)
            **kwargs: Additional arguments to pass to the ModernBertModel forward method

        Returns:
            BaseModelOutput: output of ModernBertModel with last_hidden_state, etc.
        """
        if ATTENTION_MASK in batch:
            attention_mask = batch[ATTENTION_MASK]
        else:
            attention_mask = (
                batch[CONCEPT_FEAT] != DEFAULT_VOCABULARY[PAD_TOKEN]
            ).float()

        #feature space creation
        #Each event is converted independently and has no connection to the other events.
        #"diabetes" → [0.2, -0.5, 1.1, 0.7]
        
        if "inputs_embeds" in kwargs:
            inputs_embeds = kwargs.pop("inputs_embeds")
        else:
            inputs_embeds = self.embeddings(
                input_ids=batch[CONCEPT_FEAT],
                segments=batch[SEGMENT_FEAT],
                age=batch[AGE_FEAT],
                abspos=batch[ABSPOS_FEAT],
            )
        # ---- توکن‌های تسک (اختیاری) ----
        # اگر مدل پارامتر task_tokens داشته باشد، K توکن یادگرفتنی به اول توالی چسبانده می‌شود.
        # این توکن‌ها در همهٔ لایه‌ها به تاریخچه و به هم attention می‌کنند.
        task_tokens = getattr(self, "task_tokens", None)
        n_task_tokens = 0
        if task_tokens is not None:
            n_task_tokens = task_tokens.shape[0]
            B = inputs_embeds.shape[0]
            prefix = task_tokens.unsqueeze(0).expand(B, -1, -1).to(inputs_embeds.dtype)
            inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)  # (B, K+L, H)
            prefix_mask = torch.ones(
                B, n_task_tokens, dtype=attention_mask.dtype, device=attention_mask.device
            )
            attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)  # (B, K+L)

            # رویدادهای تاریخچه به توکن‌های تسک نگاه نمی‌کنند (مسیر GRU دقیقاً مثل baseline می‌ماند).
            # اگر task_token_interaction=false، توکن‌های تسک به هم هم نگاه نمی‌کنند (آزمایش کنترل).
            interaction = getattr(self, "task_token_interaction", True)
            if hasattr(ModernBertModel, "_update_attention_mask"):
                # transformers 4.x: ماسک داخل _update_attention_mask ساخته می‌شود (پایین‌تر override شده)
                if self.config._attn_implementation == "flash_attention_2":
                    raise ValueError(
                        "Task tokens need attention masks, which flash_attention_2 does not use "
                        "in ModernBERT (transformers 4.x). Use sdpa or eager."
                    )
                self._task_token_mask_info = (n_task_tokens, interaction)
            else:
                # transformers 5.x: ماسک‌ها را خودمان می‌سازیم و به صورت dict می‌دهیم
                attention_mask = self._build_task_token_masks(
                    inputs_embeds,
                    attention_mask,
                    n_task_tokens,
                    interaction=interaction,
                )

        #Attehtion operation:
        #The model looks at the whole sequence of events and decides which ones are important to focus
        try:
            outputs = super().forward(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs
            )
        finally:
            self._task_token_mask_info = None

        # توکن‌های تسک را از خروجی جدا می‌کنیم تا بقیهٔ کد (GRU، trainer، ذخیرهٔ representation)
        # همان توالی قبلی با همان طول را ببیند.
        if n_task_tokens > 0:
            hidden = outputs.last_hidden_state
            outputs.task_token_states = hidden[:, :n_task_tokens, :]  # (B, K, H)
            outputs.last_hidden_state = hidden[:, n_task_tokens:, :]  # (B, L, H)
        else:
            outputs.task_token_states = None
        return outputs
    def _build_task_token_masks(self, inputs_embeds, attention_mask, n_task_tokens, interaction=True):
        """
        ماسک‌های full و sliding را مثل خود ModernBERT می‌سازد و بعد:
          - همیشه: رویدادهای تاریخچه (سطرهای K به بعد) به توکن‌های تسک (ستون‌های 0..K-1) نگاه نمی‌کنند.
            پس representation تاریخچه و مسیر GRU دقیقاً مثل مدل بدون توکن تسک است.
          - اگر interaction=False: توکن‌های تسک مختلف هم به هم نگاه نمی‌کنند؛ هر کدام فقط
            تاریخچه و خودش را می‌بیند.
        خروجی یک dict است که ModernBertModel (transformers 5.x) مستقیم می‌پذیرد.
        """
        from transformers.masking_utils import (
            create_bidirectional_mask,
            create_bidirectional_sliding_window_mask,
        )

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }
        B, N = attention_mask.shape
        K = n_task_tokens
        # True = اجازهٔ attention. قطر اصلی آزاد می‌ماند (هر توکن تسک به خودش نگاه می‌کند)
        block = torch.ones(K, K, dtype=torch.bool, device=inputs_embeds.device)
        block.fill_diagonal_(False)

        masks = {}
        for layer_type, fn in [
            ("full_attention", create_bidirectional_mask),
            ("sliding_attention", create_bidirectional_sliding_window_mask),
        ]:
            m = fn(**mask_kwargs)
            if m is None:  # وقتی padding نیست، ممکن است ModernBERT ماسکی نسازد
                m = torch.ones(B, 1, N, N, dtype=torch.bool, device=inputs_embeds.device)
            if m.dtype != torch.bool:
                raise ValueError(
                    f"Unexpected mask dtype {m.dtype} (attn implementation "
                    f"{self.config._attn_implementation}); no-interaction masking needs sdpa/eager."
                )
            m = m.clone()
            m[:, :, K:, :K] = False              # تاریخچه → توکن تسک: بسته
            if not interaction:
                m[:, :, :K, :K] &= ~block        # توکن تسک → توکن تسک دیگر: بسته
            masks[layer_type] = m
        return masks

     # This is an internal function in the Transformer
    #forward()
    #↓
    #prepare mask
    #  ↓
    #_update_attention_mask()   ← 🔥
    #   ↓
    #attention layers
    def _update_attention_mask(
        self, attention_mask: torch.Tensor, output_attentions: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calls super()._update_attention_mask and adds causal masking if self.is_causal=True.
        Returns:
            Tuple of:
            - Global attention mask
            - Sliding window mask for local attention
        """
        global_attention_mask, sliding_window_mask = super()._update_attention_mask(
            attention_mask, output_attentions
        )
        if self.is_causal:
            global_attention_mask = make_attention_causal(global_attention_mask)
            sliding_window_mask = make_attention_causal(sliding_window_mask)

        # توکن‌های تسک (فقط transformers 4.x؛ در 5.x این تابع صدا زده نمی‌شود)
        info = getattr(self, "_task_token_mask_info", None)
        if info is not None:
            n_task_tokens, interaction = info
            global_attention_mask = self._block_task_token_attention(
                global_attention_mask, n_task_tokens, interaction
            )
            sliding_window_mask = self._block_task_token_attention(
                sliding_window_mask, n_task_tokens, interaction
            )

        return global_attention_mask, sliding_window_mask

    @staticmethod
    def _block_task_token_attention(mask, n_task_tokens, interaction):
        """
        ماسک additive نسخهٔ 4.x (صفر = مجاز، کمینهٔ عدد = بسته) با شکل (B, 1, N, N).
          - همیشه: رویدادهای تاریخچه به توکن‌های تسک نگاه نمی‌کنند.
          - اگر interaction=False: توکن‌های تسک مختلف هم به هم نگاه نمی‌کنند.
        """
        K = n_task_tokens
        neg = torch.finfo(mask.dtype).min
        mask = mask.clone()
        mask[:, :, K:, :K] = neg
        if not interaction:
            off_diag = ~torch.eye(K, dtype=torch.bool, device=mask.device)
            block = mask[:, :, :K, :K]
            mask[:, :, :K, :K] = block.masked_fill(off_diag, neg)
        return mask
    #global_attention_mask -> every token can attend to every other token (full attention)
    #sliding_window_mask -> each token can only attend to a fixed number of tokens before it (local attention)
 

# Define MLM model on top of encoder

class CorebehrtForPretraining(CorebehrtEncoder):
    """
    Masked Language Model head for EHR pretraining.

    Adds a prediction head and linear decoder on top of CorebehrtEncoder.
    """
#Initialize base encoder (Transformer)
    def __init__(self, config):
        super().__init__(config)
        #Loss for classification over vocab
        self.loss_fct = nn.CrossEntropyLoss()
        #Prediction head that transforms hidden states to vocab space
        #Transform hidden states before prediction to improve performance (as in BERT)
        self.head = ModernBertPredictionHead(config)
        
        # Linear layer that maps from hidden size to vocab size for MLM prediction
        # Map hidden → vocab logits
        self.decoder = nn.Linear(
            config.hidden_size, config.vocab_size, bias=config.decoder_bias
        )
        #Whether to train only masked tokens (sparse prediction) or all tokens (dense prediction)
        self.sparse_prediction = self.config.sparse_prediction
        #Index in labels to ignore for sparse prediction (non-masked tokens)
        #For example, if using -100 as ignore index, then labels for non-masked tokens should be set to -100 and will not contribute to loss or backprop.
    
        self.sparse_pred_ignore_index = self.config.sparse_pred_ignore_index

    # Inspiration from ModernBertForMaskedLM

    def forward(self, batch: dict, **kwargs):
        """
        Forward pass for masked language modeling.

        Args:
            batch (dict): must contain 'concept', 'segment', 'age', 'abspos';
                          optional 'target' for labels (B, L).
            **kwargs: Additional arguments to pass to the encoder forward method

        Returns:
            BaseModelOutput: with logits and optional loss/labels if targets provided.
        """
        ## Run Transformer
        outputs = super().forward(batch, **kwargs)

        #Get contextual representations for each token from the last hidden state of the encoder
        last_hidden_state = outputs[0]

        #Get ground truth labels for masked language modeling (if provided)
        labels = batch.get(TARGET)

        #Only train on masked tokens if sparse_prediction=True
        if self.sparse_prediction and labels is not None:
            # flatten labels and output first
            labels = labels.view(-1)
            #Flatten hidden states to (B*L, H) so we can filter out non-masked tokens
            last_hidden_state = last_hidden_state.view(labels.shape[0], -1)

            # then filter out the non-masked tokens
            #Select valid (masked) tokens where labels are not equal to the ignore index
            # For example, if using -100 as ignore index, then only positions where labels != -100 will be selected for training.
            # فقط جاهایی که جواب داریم رو نگه دار
            #-100 یعنی: "اینجا رو نادیده بگیر"
            mask_tokens = labels != self.sparse_pred_ignore_index
            #Keep only masked positions
            last_hidden_state = last_hidden_state[mask_tokens]
            labels = labels[mask_tokens]

        #hidden → processed → vocab logits 
        logits = self.decoder(self.head(last_hidden_state))
        #Store predictions in outputs
        outputs.logits = logits

        #If labels exist → compute loss

        if labels is not None:
            #Calculate MLM loss 
            outputs.loss = self.get_loss(logits, labels)
            #Store labels 
            outputs.labels = labels

        #Return everything (logits, loss, labels if exist)
        return outputs

    def get_loss(self, logits, labels):
        """Calculate loss for masked language model."""
        #CrossEntropy over vocab
        return self.loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))


#Add classification head on top of Transformer
class CorebehrtForFineTuning(CorebehrtEncoder):
    """
    Fine-tuning head for downstream classification on EHR sequences.

    Adds a binary classification head (BCEWithLogits) on top of sequence outputs.
    """

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, "pos_weight", None):
            pos_weight = torch.tensor(config.pos_weight)
        else:
            pos_weight = None

        self.loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.cls = FineTuneHead(hidden_size=config.hidden_size)

    def forward(self, batch: dict, **kwargs):
        """
        Forward pass for fine-tuning.

        Args:
            batch (dict): must contain 'concept', 'segment', 'age', 'abspos', 'attention_mask';
                          optional 'target' as labels.
            **kwargs: Additional arguments to pass to the encoder forward method

        Returns:
            BaseModelOutput: with logits and optional loss if target provided.
        """
        outputs = super().forward(batch, **kwargs)

        sequence_output = outputs[0]  # Last hidden state
        logits = self.cls(sequence_output, batch[ATTENTION_MASK])
        outputs.logits = logits

        if batch.get(TARGET) is not None:
            outputs.loss = self.get_loss(logits, batch[TARGET])

        return outputs

    def get_loss(self, hidden_states, labels):
        return self.loss_fct(hidden_states.view(-1), labels.view(-1))


class CorebehrtForMultiTaskFineTuning(CorebehrtEncoder):
    """
    Multi-task fine-tuning head for multiple clinical outcomes.
    """

    def __init__(self, config):
        super().__init__(config)

        task_names = getattr(config, 'tasks', ['mortality'])

        use_relation = getattr(config, 'use_relation', False)
        head_cfg = getattr(config, 'head', {}) or {}
        if use_relation:
            self.cls = MultiTaskHeadWithRelation(
                hidden_size=config.hidden_size,
                tasks=task_names,
                num_layers=head_cfg.get('num_layers', 2),
                dropout=head_cfg.get('dropout', 0.1),
                mlp_hidden=head_cfg.get('mlp_hidden', 256),
                attn_heads=head_cfg.get('attn_heads', 1),
                rare_tasks=getattr(config, 'rare_tasks', None),
            )
            self.use_relation = True
        else:
            self.use_relation = False

        # ---- توکن‌های تسک ----
        # use_task_tokens: false  → دقیقاً همان مدل قبلی (برای بارگذاری checkpointهای قدیمی هم سازگار است)
        # use_task_tokens: true   → یک توکن یادگرفتنی برای هر تسک داخل Transformer
        self.use_task_tokens = getattr(config, 'use_task_tokens', False)
        if self.use_task_tokens and self.use_relation:
            raise ValueError("use_task_tokens and use_relation cannot be used together.")
        if self.use_task_tokens:
            self.task_tokens = nn.Parameter(
                torch.randn(len(task_names), config.hidden_size) * config.initializer_range
            )
            # true: توکن‌های تسک به هم نگاه می‌کنند | false: آزمایش کنترل، هر توکن فقط تاریخچه را می‌بیند
            self.task_token_interaction = getattr(config, 'task_token_interaction', True)
            logger.info(
                f"[TASK TOKENS] enabled: {len(task_names)} task tokens of size {config.hidden_size}, "
                f"interaction={self.task_token_interaction}"
            )
        else:
            logger.info("[TASK TOKENS] disabled")

        if not self.use_relation:
            extra_dim = config.hidden_size if self.use_task_tokens else 0
            self.task_heads = nn.ModuleDict({
                task: FineTuneHead(hidden_size=config.hidden_size, extra_dim=extra_dim)
                for task in task_names
            })

        pos_weights = getattr(config, 'pos_weights', {})
        loss_fct_cfg = getattr(config, 'loss_function', None)

        if loss_fct_cfg is not None and 'FocalLoss' in str(loss_fct_cfg.get('_target_', '')):
            self.loss_fcts = nn.ModuleDict({
                task: FocalLoss(
                    alpha=loss_fct_cfg.get('alpha', None),
                    gamma=loss_fct_cfg.get('gamma', 2.0),
                    pos_weight=torch.tensor([pos_weights[task]])
                    if task in pos_weights else None
                )
                for task in task_names
            })
        else:
            self.loss_fcts = nn.ModuleDict({
                task: nn.BCEWithLogitsLoss(
                    pos_weight=torch.tensor([pos_weights[task]])
                    if task in pos_weights else None
                )
                for task in task_names
            })

        # ← بلوک جدید: خواندن وزن هر تسک برای ترکیب loss نهایی
        # ---------- لاگ کامل و شفاف از مکانیزم‌های فعال ----------
        loss_class_name = type(list(self.loss_fcts.values())[0]).__name__
        logger.info(f"[LOSS CONFIG] Loss function class in use: {loss_class_name}")
        if loss_class_name == "FocalLoss":
            sample_loss = list(self.loss_fcts.values())[0]
            logger.info(f"[LOSS CONFIG] FocalLoss params: alpha={sample_loss.alpha}, gamma={sample_loss.gamma}")

        
        self.task_names = task_names
        self.task_loss_weights = getattr(config, 'task_loss_weights', {})
        logger.info(f"[LOSS CONFIG] task_loss_weights: {self.task_loss_weights}")
         # --- Augmentation Consistency ---
        self.aug_consistency_threshold = getattr(config, 'aug_consistency_threshold', 0.0005)  # ← اول threshold
        task_prevalences = getattr(config, 'task_prevalences', {})
        self.rare_tasks = {
            task for task in task_names
            if task_prevalences.get(task, 1.0) < self.aug_consistency_threshold  # ← حالا درسته
        }
        logger.info(f"[AUG CONSISTENCY] rare_tasks identified: {self.rare_tasks}")

        self.aug_consistency_weight = getattr(config, 'aug_consistency_weight', 0.1)
        self.aug_mask_ratio = getattr(config, 'aug_mask_ratio', 0.15)
        # projection head: CLS embedding → compact space برای MSE
        self.aug_proj = nn.Linear(config.hidden_size, config.hidden_size)
        logger.info(
            f"[AUG CONSISTENCY] threshold={self.aug_consistency_threshold}, "
            f"weight={self.aug_consistency_weight}, mask_ratio={self.aug_mask_ratio}"
        )
        self.adapter_tasks = getattr(config, 'adapter_tasks', [])
        self.adapter_bottleneck_dim = getattr(config, 'adapter_bottleneck_dim', 64)
        self.adapter_ortho_weight = getattr(config, 'adapter_ortho_weight', 0.01)

        self.adapters = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(config.hidden_size, self.adapter_bottleneck_dim),
                nn.Tanh(),
                nn.Linear(self.adapter_bottleneck_dim, config.hidden_size),
            )
            for task in self.adapter_tasks
            if task in self.task_names
        })

        logger.info(
        f"[ADAPTER] Tasks with adapters: {list(self.adapters.keys())}, "
        f"bottleneck_dim={self.adapter_bottleneck_dim}, "
        f"ortho_weight={self.adapter_ortho_weight}"
    )

    
    def _augment_batch(self, batch: dict) -> dict:
       
        aug_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

        concepts = aug_batch[CONCEPT_FEAT]  # (B, L)
        pad_id = DEFAULT_VOCABULARY[PAD_TOKEN]

        # فقط non-padding positions رو mask کن
        non_pad_mask = (concepts != pad_id)  # (B, L)

        # رندوم mask با احتمال aug_mask_ratio
        rand = torch.rand_like(concepts.float())
        mask = (rand < self.aug_mask_ratio) & non_pad_mask

        # mask token = pad_id (ساده‌ترین روش)
        aug_batch[CONCEPT_FEAT] = concepts.masked_fill(mask, pad_id)

        # attention_mask هم باید آپدیت بشه
        if ATTENTION_MASK in aug_batch:
            aug_batch[ATTENTION_MASK] = aug_batch[ATTENTION_MASK] * (~mask).float()

        return aug_batch

    def _get_cls_embedding(self, sequence_output: torch.Tensor) -> torch.Tensor:
        """CLS token (position 0) رو برمی‌گردونه."""
        return self.aug_proj(sequence_output[:, 0, :])  # (B, H)

    def _compute_aug_consistency_loss(
        self,
        batch: dict,
        labels: torch.Tensor,
        sequence_output: torch.Tensor,
    ) -> torch.Tensor:
        """
        برای task‌هایی که prevalence < threshold هستن،
        MSE بین CLS embedding اصلی و masked رو حساب می‌کنه.
        فقط روی positive samples اعمال میشه.
        """
        aug_loss = torch.tensor(0.0, device=sequence_output.device)
        n_rare_tasks = 0
                    # augmented forward pass
        aug_batch = self._augment_batch(batch)
        aug_outputs = super().forward(aug_batch)
        cls_aug = self._get_cls_embedding(aug_outputs[0])  # (B, H)
        # CLS embedding اصلی
        cls_orig = self._get_cls_embedding(sequence_output)  # (B, H)

        for i, task in enumerate(self.task_names):
            task_labels = labels[:, i]  # (B,)
            if task not in self.rare_tasks:
                continue

            # فقط positive samples
            pos_mask = task_labels == 1
            if pos_mask.sum() == 0:
                continue  # هیچ positive‌ای در این batch نیست

            # MSE فقط روی positive samples
            mse = F.mse_loss(
            cls_orig[pos_mask],
            cls_aug[pos_mask],
            reduction='mean'
            )
            aug_loss = aug_loss + mse
            n_rare_tasks += 1

            logger.debug(
                f"[AUG CONSISTENCY] task={task}, "
                f"n_pos={pos_mask.sum().item()}, mse={mse.item():.4f}"
            )

        if n_rare_tasks > 0:
            aug_loss = aug_loss / n_rare_tasks
            logger.info(f"[AUG CONSISTENCY] fired: n_rare_tasks={n_rare_tasks}, avg_mse={aug_loss.item():.4f}"
            )
        else:
            logger.info("[AUG CONSISTENCY] skipped: no positive rare-task samples in this batch")

        return aug_loss



    def forward(self, batch: dict, **kwargs):
        outputs = super().forward(batch, **kwargs)
        sequence_output = outputs[0]
        task_states = outputs.task_token_states  # خروجی توکن‌های تسک (B, K, H) یا None

        if self.use_relation:
            outputs.logits = self.cls(sequence_output, batch[ATTENTION_MASK])
            if batch.get(TARGET) is not None:
                total_loss = 0
                labels = batch[TARGET]
                for i, task in enumerate(self.task_names):
                    task_loss = self.loss_fcts[task](
                        outputs.logits[:, i].view(-1),
                        labels[:, i].view(-1)
                    )
                    total_loss += task_loss
             
                aug_loss = self._compute_aug_consistency_loss(
                batch, labels, sequence_output
                )
                total_loss = total_loss + self.aug_consistency_weight * aug_loss
                outputs.loss = total_loss

        else:
            # --- compute adapter outputs once ---
            cls_orig = sequence_output[:, 0, :]  # (B, H)
            adapter_outputs = {}
            for task in self.adapters:
                adapter_outputs[task] = self.adapters[task](cls_orig) + cls_orig  # residual

            all_logits = {}
            for i, task in enumerate(self.task_names):
                # خروجی توکن تسک i (اگر فعال باشد) کنار x به MLP همان تسک می‌رود
                task_vec = task_states[:, i, :] if task_states is not None else None
                if task in adapter_outputs:

                    adapted_seq = sequence_output.clone()
                    adapted_seq[:, 0, :] = adapter_outputs[task]
                    all_logits[task] = self.task_heads[task](
                        adapted_seq, batch[ATTENTION_MASK], task_vec=task_vec
                    )
                else:
                    all_logits[task] = self.task_heads[task](
                        sequence_output, batch[ATTENTION_MASK], task_vec=task_vec
                    )

            outputs.logits = torch.stack(
                [all_logits[task] for task in self.task_names], dim=1
            )

            if batch.get(TARGET) is not None:
                total_loss = 0
                labels = batch[TARGET]
                for i, task in enumerate(self.task_names):
                    task_loss = self.loss_fcts[task](
                        all_logits[task].view(-1),
                        labels[:, i].view(-1)
                    )
                    task_weight = self.task_loss_weights.get(task, 1.0)
                    total_loss += task_weight * task_loss

                # Augmentation Consistency
                aug_loss = self._compute_aug_consistency_loss(
                    batch, labels, sequence_output
                )
                total_loss = total_loss + self.aug_consistency_weight * aug_loss

                        # Orthogonality loss
                ortho_loss = self._compute_ortho_loss(adapter_outputs)
                total_loss = total_loss + self.adapter_ortho_weight * ortho_loss

                if self.training and torch.rand(1).item() < 0.01:
                    logger.debug(
                        f"[LOSS BREAKDOWN] total={total_loss.item():.4f}, "
                        f"aug={aug_loss.item():.4f}, "
                        f"ortho={ortho_loss.item():.4f}"
                    )
                outputs.loss = total_loss

        return outputs


    def _compute_ortho_loss(self, adapter_outputs: dict) -> torch.Tensor:
        keys = list(adapter_outputs.keys())
        if len(keys) < 2:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        ortho_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        n_pairs = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a = F.normalize(adapter_outputs[keys[i]], dim=-1)
                b = F.normalize(adapter_outputs[keys[j]], dim=-1)
                cos = (a * b).sum(dim=-1)  # (B,)
                ortho_loss = ortho_loss + cos.pow(2).mean()
                n_pairs += 1

        logger.debug(f"[ORTHO LOSS] {ortho_loss.item():.4f} over {n_pairs} pairs")
        return ortho_loss / max(n_pairs, 1)
    
