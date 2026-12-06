import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from strata_control import split_engine as S


class PackedLaunch(unittest.TestCase):
    def test_packed_sidecars_are_forwarded_only_to_supported_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            profile = p/"routes.bin"
            profile.write_bytes(bytes(2*S.LAYERS*S.EXPERTS*4))
            (p/"draft_vocab_en.bin").write_bytes(b"v")
            exe = p/"strata-split-4"
            exe.write_bytes(b"old binary")
            args = ["--native-dense-gguf", str(p/"dense.gguf"), "--pack", str(p/"pack"),
                    "--embd-gguf", str(p/"token.gguf"), "--ple-gguf", str(p/"ple.gguf"),
                    "--mtp", "mtp", "--max-context", "131072"]
            cfg = {"split_engine": "on", "split_hybrid": True, "args": args, "exe":"native",
                   "cwd":tmp, "env":{"FNX_EXPERT_PROFILE":str(profile)}}
            model = S.ModelFacts({"Q8_0":144}, int(119.53*S.GIB), "BF16", {"Q8_0":144, "BF16":48},
                                 int(49*S.GIB), 48,512,"F8_E4M3","Q8_0",True)
            cards = [S.Card(i,"RTX 3090",24576,86,free_mib=24000) for i in range(4)]
            kw = dict(exe_for_cards=lambda n,cc:str(exe), system="linux", probe=lambda _:cards,
                      ram=lambda:(256,240))
            with patch.object(S,"scan_packed_model",return_value=model):
                self.assertFalse(S.apply_to_config(cfg,**kw).use_split)
                exe.write_bytes(b"FNX_Q8_PACK FNX_EMBD_GGUF FNX_PLE_GGUF")
                self.assertTrue(S.apply_to_config(cfg,**kw).use_split)
            self.assertEqual(cfg["env"]["FNX_Q8_PACK"],str(p/"pack"))
            self.assertEqual(cfg["env"]["FNX_EMBD_GGUF"],str(p/"token.gguf"))
            self.assertEqual(cfg["env"]["FNX_PLE_GGUF"],str(p/"ple.gguf"))
            self.assertEqual(cfg["split_fallback"]["args"],args)

    def test_missing_companion_fails_closed(self):
        with self.assertRaises(ValueError):
            S.packed_inputs(["--native-dense-gguf","/dense"])
