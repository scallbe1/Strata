"""Sizing tests: no GPU, no model downloads."""
import unittest
from strata_control import split_engine as S


class HybridMemory(unittest.TestCase):
    def setUp(self):
        self.cards = [S.Card(i, "RTX 3090", 24576, 86, free_mib=24000) for i in range(4)]
        self.model = S.ModelFacts({"Q8_0": 144}, int(119.53 * S.GIB), "Q8_0",
                                  {"Q8_0": 144}, int(49 * S.GIB), 48, 512)

    def test_four_cards_and_full_host_copy(self):
        p = S.plan_hybrid_memory(self.cards, self.model, 240)
        self.assertTrue(p.feasible, p.reasons)
        self.assertGreater(p.cold_expert_gib, 60)
        self.assertGreater(p.host_required_gib, 190)
        self.assertAlmostEqual(p.gpu_expert_gib_per_card * 4 + p.cold_expert_gib, 119.53, places=2)

    def test_insufficient_ram_even_if_cold_slice_fits(self):
        self.assertFalse(S.plan_hybrid_memory(self.cards, self.model, 150).feasible)

    def test_smallest_device_and_unknown_free(self):
        p = S.plan_hybrid_memory(self.cards, self.model, 240)
        self.cards[-1].free_mib = 14000
        self.assertGreater(S.plan_hybrid_memory(self.cards, self.model, 240).cold_expert_gib, p.cold_expert_gib)
        self.cards[-1].free_mib = None
        self.assertFalse(S.plan_hybrid_memory(self.cards, self.model, 240).feasible)

    def test_no_vram_and_invalid_ram(self):
        self.cards[0].free_mib = 8000
        self.assertFalse(S.plan_hybrid_memory(self.cards, self.model, 240).feasible)
        self.assertFalse(S.plan_hybrid_memory(self.cards, self.model, float("nan")).feasible)

    def test_existing_default_still_refuses(self):
        d = S.decide(enabled=True, system="linux", cards=self.cards, model=self.model,
                     ram_total_gib=256, ram_available_gib=240, allow_untested=True)
        self.assertFalse(d.use_split)
        self.assertIn("do not fit", d.line)


if __name__ == "__main__":
    unittest.main()
