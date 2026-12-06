import tempfile
import unittest
from pathlib import Path
from strata_control import split_engine as S


class HybridLaunch(unittest.TestCase):
    def setUp(self):
        self.cards = [S.Card(i, "RTX 3090", 24576, 86, free_mib=24000) for i in range(4)]
        self.model = S.ModelFacts({"Q8_0": 144}, int(119.53*S.GIB), "Q8_0", {"Q8_0": 144},
                                  int(49*S.GIB), 48, 512)

    def decide(self, **kwargs):
        params = dict(enabled=True, system="linux", cards=self.cards, model=self.model,
                      ram_total_gib=256, ram_available_gib=240, allow_untested=True, hybrid=True)
        params.update(kwargs)
        return S.decide(**params)

    def test_hybrid_explicit_only(self):
        self.assertTrue(S.hybrid_requested({"split_hybrid": True}, "on"))
        for mode in ("auto", "off"):
            self.assertFalse(S.hybrid_requested({"split_hybrid": True}, mode))
        self.assertFalse(S.hybrid_requested({"split_hybrid": "true"}, "on"))
        self.assertFalse(self.decide(hybrid=False).use_split)

    def test_hybrid_refusals(self):
        self.assertTrue(self.decide().use_split)
        self.assertFalse(self.decide(ram_available_gib=150).use_split)
        self.assertFalse(self.decide(context=262144).use_split)
        self.assertFalse(self.decide(cards=self.cards[:2]).use_split)
        self.model.ple_type = "FP8"
        self.assertFalse(self.decide().use_split)

    def test_config_preserves_fallback(self):
        base = {"exe": "native", "args": ["--native", "m"], "env": {"FNX_EXPERT_PROFILE": "/profile"}}
        d = self.decide()
        cfg = S.split_config(base, d, exe="split", native="m", mtp_dir="mtp", draft_vocab="v", context=131072)
        self.assertGreaterEqual(float(cfg["env"]["FNX_EXPERT_RAM_GIB"]), d.hybrid.cold_expert_gib)
        self.assertEqual(cfg["env"]["FNX_ARENA"], "0")
        self.assertEqual(cfg["args"][cfg["args"].index("--batch")+1], "1")
        self.assertEqual(cfg["split_fallback"]["env"], base["env"])

    def test_profile_and_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            profile = p / "routes.bin"
            profile.write_bytes(b"x")
            cfg = {"split_engine": "on", "split_hybrid": True, "exe": "native",
                   "args": ["--native", "m.gguf", "--mtp", "mtp", "--max-context", "131072"],
                   "env": {"FNX_EXPERT_PROFILE": str(profile)}, "cwd": tmp}
            (p / "draft_vocab_en.bin").write_bytes(b"v")
            kw = dict(exe_for_cards=lambda n, cc: str(p / "strata-split-4"), system="linux",
                      probe=lambda _: self.cards, ram=lambda: (256, 240), scan=lambda _: self.model)
            self.assertFalse(S.apply_to_config(cfg, **kw).use_split)
            profile.write_bytes(b"\0" * (2 * S.LAYERS * S.EXPERTS * 4))
            self.assertTrue(S.apply_to_config(cfg, **kw).use_split)
            self.assertEqual(cfg["exe"], str(p / "strata-split-4"))


if __name__ == "__main__":
    unittest.main()
