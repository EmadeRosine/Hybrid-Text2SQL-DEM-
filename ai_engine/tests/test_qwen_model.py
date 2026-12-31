import unittest
from unittest.mock import MagicMock
from app.models.local.qwen_model import QwenLocalModel, QwenGenerationConfig

class FakeTensor:
    def __init__(self, n=3): self.shape=(1,n)
    def __getitem__(self, item): return self
    def to(self, device): return self

class FakeEncoding(dict):
    def to(self, device): return self

class FakeTorch:
    class inference_mode:
        def __enter__(self): return self
        def __exit__(self,*args): return False
    class cuda:
        @staticmethod
        def is_available(): return False
        @staticmethod
        def empty_cache(): pass

class QwenWrapperTests(unittest.TestCase):
    def test_default_model(self):
        self.assertEqual(QwenLocalModel().model_id, "Qwen/Qwen2.5-0.5B-Instruct")
    def test_generation_config_defaults(self):
        c=QwenGenerationConfig(); self.assertEqual(c.max_new_tokens,220); self.assertFalse(c.do_sample)
    def test_invalid_token_count(self):
        with self.assertRaises(ValueError): QwenGenerationConfig(max_new_tokens=0)
    def test_sampling_rejected_to_preserve_baseline(self):
        with self.assertRaises(ValueError): QwenGenerationConfig(do_sample=True)
    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError): QwenLocalModel().generate("  ")
    def test_injected_model_generates_only_new_tokens(self):
        tok=MagicMock(); tok.apply_chat_template.return_value="rendered"; tok.eos_token_id=2
        tok.return_value=FakeEncoding(input_ids=FakeTensor(3))
        model=MagicMock(); model.generate.return_value=[FakeTensor(5)]
        tok.decode.return_value="SELECT 1"
        obj=QwenLocalModel(tokenizer=tok,model=model,torch_module=FakeTorch,device="cpu")
        self.assertEqual(obj.generate("question"),"SELECT 1")
        model.generate.assert_called_once()
        self.assertEqual(obj.device,"cpu")
    def test_metadata_shape(self):
        tok=MagicMock(); tok.eos_token_id=2; tok.return_value=FakeEncoding(input_ids=FakeTensor(2))
        tok.decode.return_value="SELECT 1"
        model=MagicMock(); model.generate.return_value=[FakeTensor(3)]
        obj=QwenLocalModel(tokenizer=tok,model=model,torch_module=FakeTorch,device="cpu")
        result=obj.generate_with_metadata("question")
        self.assertEqual(result["text"],"SELECT 1"); self.assertEqual(result["model_id"],"Qwen/Qwen2.5-0.5B-Instruct")
    def test_unload_resets_state(self):
        obj=QwenLocalModel(tokenizer=object(),model=object(),torch_module=FakeTorch)
        obj.unload(); self.assertFalse(obj.loaded); self.assertIsNone(obj.model)

if __name__ == "__main__": unittest.main()
