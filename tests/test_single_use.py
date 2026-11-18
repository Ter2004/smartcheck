"""single_use.claim: the first claim of a nonce wins, also when threads race."""
import threading
import unittest

from app.services import single_use


class SingleUseTests(unittest.TestCase):
    def test_first_claim_wins_until_expiry(self):
        self.assertTrue(single_use.claim("t", "n1", 30, now=1000.0))
        self.assertFalse(single_use.claim("t", "n1", 30, now=1010.0))
        self.assertTrue(single_use.claim("other-kind", "n1", 30, now=1010.0))
        self.assertTrue(single_use.claim("t", "n1", 30, now=1031.0))      # expired, freed

    def test_threads_racing_on_one_nonce_get_one_winner(self):
        barrier = threading.Barrier(16)
        wins = []

        def race():
            barrier.wait()
            wins.append(single_use.claim("race", "same-nonce", 30))

        threads = [threading.Thread(target=race) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wins.count(True), 1)


if __name__ == "__main__":
    unittest.main()
