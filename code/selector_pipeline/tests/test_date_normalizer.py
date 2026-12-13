import unittest
from datetime import date
from verl.rema_trainer.memory.utils.date_normalizer import normalize_text, normalize_facts, parse_session_date

class T(unittest.TestCase):
    def n(self, t, d): return normalize_text(t, d)[0]
    def test_parse(self):
        self.assertEqual(parse_session_date("1:56 pm on 8 May, 2023"), date(2023,5,8))
        self.assertIsNone(parse_session_date("sometime")); self.assertIsNone(parse_session_date(None))
        self.assertIsNone(parse_session_date("1 pm on 31 February, 2023"))
    def test_basic(self):
        d=date(2023,7,6)
        self.assertEqual(self.n("Melanie took the kids to the museum yesterday",d),"Melanie took the kids to the museum on 5 July 2023")
        self.assertEqual(self.n("Jon gave a talk last week",date(2023,6,9)),"Jon gave a talk in the week before 9 June 2023")
        self.assertEqual(self.n("Joanna made a dessert last Friday",date(2022,9,14)),"Joanna made a dessert on the Friday before 14 September 2022")
        self.assertEqual(self.n("They go camping next month",date(2023,12,25)),"They go camping in January 2024")
        self.assertEqual(self.n("She moved last month",date(2023,1,2)),"She moved in December 2022")
        self.assertEqual(self.n("Bought a snake a year ago",date(2023,1,27)),"Bought a snake in 2022")
        self.assertEqual(self.n("Left 4 days ago",date(2023,3,2)),"Left on 26 February 2023")
        self.assertEqual(self.n("Met two weeks ago",date(2023,3,2)),"Met 2 weeks before 2 March 2023")
        self.assertEqual(self.n("Went out last night",date(2023,1,1)),"Went out on the night of 31 December 2022")
        self.assertEqual(self.n("Ran over this weekend",date(2023,1,1)),"Ran over the weekend of 1 January 2023")
    def test_prepositions(self):
        self.assertEqual(self.n("Since last month he trains",date(2023,5,1)),"Since April 2023 he trains")
        self.assertEqual(self.n("Yesterday Sam ran",date(2023,5,2)),"On 1 May 2023 Sam ran")
    def test_possessive(self):
        self.assertEqual(self.n("Bonded during yesterday's class.",date(2023,2,4)),"Bonded during yesterday's class (3 February 2023).")
    def test_untouched(self):
        for t in ("John has been busy recently","It was last winter","This Friday is free","At last she won","Last time they met"):
            self.assertEqual(normalize_text(t,date(2023,5,1)),(t,0))
        self.assertEqual(normalize_text("yesterday",None),("yesterday",0))
        self.assertEqual(normalize_text("last summer",date(2022,11,9))[1],0)
        self.assertEqual(self.n("Was in Bogota last summer",date(2023,2,4)),"Was in Bogota in summer 2022")
    def test_idempotent(self):
        d=date(2022,9,14)
        for t in ("a last week","b yesterday","c last Friday","d two weeks ago","e this weekend","f a few days ago","g yesterday's x"):
            once=self.n(t,d)
            if "'s" in t: continue
            self.assertEqual(self.n(once,d),once)
    def test_recover(self):
        turns=[{"dia_id":"D1:1","session_time":"1:00 pm on 25 April, 2023","text":"Hi Gina! Yesterday, I went to a fair to show off my studio. I love dancing."}]
        f=[{"speaker":"Jon","dia_id":"D1:1","fact":"Jon went to a fair to show off his studio"},{"speaker":"Jon","dia_id":"D1:1","fact":"Jon loves dancing"}]
        out,s=normalize_facts(f,turns)
        self.assertEqual(out[0]["fact"],"Jon went to a fair to show off his studio (24 April 2023)")
        self.assertEqual(out[1]["fact"],"Jon loves dancing"); self.assertEqual(s,{"rewritten":0,"recovered":1})
        self.assertEqual(f[0]["fact"],"Jon went to a fair to show off his studio")
    def test_no_recover_when_ambiguous(self):
        turns=[{"dia_id":"D1:1","session_time":"1:00 pm on 25 April, 2023","text":"Yesterday I went to a fair and last week I went to a show at the studio"}]
        out,s=normalize_facts([{"speaker":"Jon","dia_id":"D1:1","fact":"Jon went to a fair and a studio show"}],turns)
        self.assertEqual(s["recovered"],0)
    def test_no_recover_for_states(self):
        turns=[{"dia_id":"D1:1","session_time":"1:00 pm on 24 March, 2022","text":"Been quite a ride - in a good way - had an audition yesterday for a writing gig."}]
        for f in ("Joanna is in a good way","Joanna wants a writing gig audition"):
            self.assertEqual(normalize_facts([{"speaker":"Joanna","dia_id":"D1:1","fact":f}],turns)[1]["recovered"],0)
        self.assertEqual(normalize_facts([{"speaker":"Joanna","dia_id":"D1:1","fact":"Joanna had an audition for a writing gig"}],turns)[0][0]["fact"],"Joanna had an audition for a writing gig (23 March 2022)")
    def test_bad_input(self):
        out,s=normalize_facts(["x",{"fact":None},{"fact":"a yesterday","dia_id":["D9:1"]},{"fact":"b yesterday","dia_id":5}],[{"dia_id":"D1:1","session_time":"1:00 pm on 25 April, 2023","text":""}])
        self.assertEqual(len(out),4); self.assertEqual(s["rewritten"],2)
if __name__ == "__main__": unittest.main()
