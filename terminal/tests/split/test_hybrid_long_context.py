import unittest
from pathlib import Path
import tempfile
from strata_control import split_engine as S

class HybridLongContext(unittest.TestCase):
    def setUp(self):
        self.cards = [S.Card(i,"RTX 3090",24576,86,free_mib=24000) for i in range(4)]
        self.model = S.ModelFacts({"Q8_0":144}, int(119.53*S.GIB),"Q8_0",{"Q8_0":144},
                                 int(49*S.GIB),48,512)
    def decide(self, **kw):
        args = dict(enabled=True, system="linux", cards=self.cards, ram_total_gib=256,
                    ram_available_gib=240, model=self.model, allow_untested=True, hybrid=True)
        args.update(kw)
        return S.decide(**args)
    def test_context_gate_and_budget(self):
        short = self.decide()
        self.assertFalse(self.decide(context=262144).use_split)
        long = self.decide(context=262144, hybrid_long_context=True)
        self.assertTrue(long.use_split, long.reasons)
        self.assertFalse(self.decide(context=262145, hybrid_long_context=True).use_split)
        self.assertGreater(long.hybrid.cold_expert_gib, short.hybrid.cold_expert_gib)
        self.assertEqual(long.hybrid.gpu_overhead_gib, short.hybrid.gpu_overhead_gib + 2)
        cards = [S.Card(i,"RTX 3090",24576,86,free_mib=12000) for i in range(4)]
        self.assertFalse(self.decide(context=262144, hybrid_long_context=True,cards=cards).use_split)
    def test_launch_guard_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            profile = p/"profile"
            profile.write_bytes(bytes(2*S.LAYERS*S.EXPERTS*4))
            (p/"draft_vocab_en.bin").write_bytes(b"v")
            exe = p/"strata-split-4"
            exe.write_bytes(b"old")
            args = ["--native","m.gguf","--mtp","mtp","--max-context","262144"]
            cfg = dict(split_engine="on",split_hybrid=True,split_hybrid_long_context=True,
                       args=args,exe="native",cwd=tmp,env={"FNX_EXPERT_PROFILE":str(profile)})
            kw = dict(exe_for_cards=lambda n,cc:str(exe),system="linux",probe=lambda _:self.cards,
                      ram=lambda:(256,240),scan=lambda _:self.model)
            self.assertFalse(S.apply_to_config(cfg,**kw).use_split)
            exe.write_bytes(b"FNX_HYBRID_LONG_CONTEXT")
            self.assertTrue(S.apply_to_config(cfg,**kw).use_split)
            self.assertEqual(cfg["env"]["FNX_HYBRID_LONG_CONTEXT"],"1")
            self.assertEqual(cfg["env"]["FNX_PF_ROWS"],"4096")
            self.assertEqual(cfg["env"]["FNX_PF_PASS"],"2")
            self.assertEqual(cfg["split_fallback"]["args"],args)
            self.assertEqual(cfg["args"][cfg["args"].index("--batch")+1],"1")
