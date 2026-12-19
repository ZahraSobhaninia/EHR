import sys
sys.path.insert(0, ".")

from transformers import ModernBertConfig
from corebehrt.modules.model.model import CorebehrtForMultiTaskFineTuning

print("IMPORT OK: no syntax errors in model.py")

# از کانفیگ واقعی ModernBERT شروع می‌کنیم (همه‌ی فیلدهای لازمش پیش‌فرض داره)
# فقط کوچیکش می‌کنیم برای سرعت، و فیلدهای سفارشی خودمون رو اضافه می‌کنیم
fake_cfg = ModernBertConfig(
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=1,
    intermediate_size=32,
    vocab_size=10,
)
fake_cfg.tasks = ["CAR", "Mortality", "OSSI"]
fake_cfg.pos_weights = {"CAR": 5.2, "Mortality": 9.3, "OSSI": 19.1}
fake_cfg.task_loss_weights = {"CAR": 0.3, "Mortality": 1.0, "OSSI": 0.3}
fake_cfg.use_relation = False
fake_cfg.loss_function = None

try:
    model = CorebehrtForMultiTaskFineTuning(fake_cfg)
    print("INIT OK: model built without crashing")
    print(f"model.task_loss_weights = {model.task_loss_weights}")
    assert model.task_loss_weights == {"CAR": 0.3, "Mortality": 1.0, "OSSI": 0.3}, \
        "FAIL: task_loss_weights not stored correctly!"
    print("ATTRIBUTE TEST PASSED: task_loss_weights correctly read from config")
except Exception as e:
    print(f"INIT FAILED:")
    print(f"  {type(e).__name__}: {e}")
