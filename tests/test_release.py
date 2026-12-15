import csv
import unittest
from pathlib import Path

from guard.prepare import partition, consistent, convert, select


class ReleaseTests(unittest.TestCase):
    def test_grouping(self):
        self.assertEqual(partition("pinzas_tela_azul_11_jpg")[0], "val")
        self.assertEqual(partition("tijeras_rectas_tela_blanca_44_jpg")[0], "id_test")
        self.assertEqual(partition("bisturi_charola_medio_1_jpg")[0], "shift")
        self.assertIsNone(partition("bisturi11_jpg"))
        self.assertIsNone(partition("instrumental_0005_jpg"))
        self.assertFalse(consistent("tijeras_curvasc_2_jpg", ["4 .5 .5 .3 .3"]))

    def test_conversion(self):
        rows = convert("5 .1 .1 .9 .1 .9 .9 .1 .9")
        self.assertEqual(list(map(float,rows[0].split())),[3,.5,.5,.8,.8])
        with self.assertRaises(ValueError):
            convert("4 .5 .5 0 0")

    def test_near_duplicates(self):
        rows = [dict(split=split, original=str(i), pixels=str(i), phash=ph, group=str(i))
                for i,(split,ph) in enumerate([("train","aa"), ("shift","ab")])]
        accepted,excluded = select(rows)
        self.assertEqual(accepted[0]["split"],"shift")
        self.assertEqual(len(excluded),1)

    @unittest.skipUnless(Path("data/merged/snapshot.json").exists(),"Build the release first")
    def test_disjoint(self):
        seen, sources, groups, hashes = set(), set(), set(), []
        for name in ["train","val","id_test","sealed/shift"]:
            with Path("data",name+".csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            batch = []
            for r in rows:
                self.assertEqual(r["split"],Path(name).name)
                self.assertNotIn(r["group"],groups)
                key = Path(r["original"]).name.split(".rf.")[0]
                self.assertNotIn(key,sources)
                sources.add(key)
                self.assertNotIn(r["sha256"],seen)
                seen.add(r["sha256"])
                ph = int(r["phash"],16)
                self.assertFalse(any((ph^other).bit_count() <= 6 for other in hashes))
                batch.append(ph)
                if "WhatsApp" in key:
                    self.assertEqual(name,"train")
                    self.assertTrue(key.endswith(".jpeg"))
            hashes.extend(batch)
            groups.update(r["group"] for r in rows)
