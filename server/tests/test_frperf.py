"""Local performance collection from a clean start, log rotation and crash."""
import json
from pathlib import Path
import tempfile
import unittest

import frperf


class LocalReport(unittest.TestCase):
    def test_only_new_activity_no_raw_text_and_bounded_history(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            game = root / 'beamng.log'
            game.write_text('VRAM high 7755 MiB of 8017 MiB\n')
            server = root / 'server.log'
            report = frperf.Session(root / 'reports', root, {'SECRET':'private'}, server)
            with game.open('a') as f:
                f.write('VRAM high 2769 MiB of 8017 MiB\n')
                f.write("WARN private | texture invalid filepath '/x/cliff_contact_v2/roughness.data.dds'\n")
                f.write('FR421 {"client":true,"roadTiles":10}\n')
                f.write('FR421 {"client":true,"roadTiles":')
            server.write_text('FR421 {"worker":54,"cdae":[2,7800,4800],"ms":{"signs_tile":[2,30,18]}}\n')
            report.save()
            with game.open('a') as f:
                f.write('21}\n')
            report.save()
            game.write_text('perf hitch 100 ms\n')
            report.save()
            self.assertEqual(report.peak, {'gameSampledVramMiB':2769, 'roadTiles':21})
            self.assertEqual(report.data['stages']['signs_tile']['meanMs'], 15)
            self.assertEqual(report.data['serializedCdae']['bytes'], 7800)
            self.assertEqual(report.counts['invalid path'], 1)
            self.assertEqual(report.counts['hitches'], 1)
            for i in range(200):
                report.line('FR421 {"client":true,"roadTiles":2}')
            report.save()
            text = (root/'reports/session.json').read_text()
            self.assertNotIn('private', text)
            self.assertEqual(len(json.loads(text)['recent']), 120)
            self.assertTrue((root/'reports/summary.txt').is_file())
