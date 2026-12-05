import unittest
from benchmarks.search_v0201 import partition, assembly_body, mca_rank, choose

class SearchContract(unittest.TestCase):
    def test_file_split(self):
        items=[dict(repository='external',source_file=str(i//3),id=i) for i in range(90)]
        a,b=partition(items)
        self.assertTrue(a and b)
        self.assertFalse({x['source_file'] for x in a}&{x['source_file'] for x in b})
        self.assertEqual((a,b),partition(items))
    def test_machine_model(self):
        self.assertEqual(mca_rank('Block RThroughput: 1.5\nTotal Cycles: 100\nTotal uOps: 200',9),(1.5,100,200,9))
        with self.assertRaises(ValueError): mca_rank('Block RThroughput: 1',9)
        with self.assertRaises(ValueError): assembly_body('0000 <superopt>:\n  0: e8 callq foo\n  1: c3 retq')
    def test_selection(self):
        base=dict(machine=b'a',rank=(2,200,200,3),proof='PASS')
        fast=dict(machine=b'b',rank=(1,100,200,8),proof='PASS')
        bad=dict(machine=b'c',rank=(0,0,0,1),proof='FAIL')
        duplicate=dict(machine=b'a',rank=(0,0,0,1),proof='PASS')
        self.assertIs(choose(base,[bad,duplicate,fast]),fast)
        self.assertIs(choose(base,[bad,duplicate]),base)
