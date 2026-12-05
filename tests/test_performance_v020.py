import unittest
from benchmarks.performance_v020 import aggregate, machine_bytes, interval

class PerformanceContract(unittest.TestCase):
    def test_machine_identity(self):
        a='00001100 <superopt>:\n 1100: 48 89 f8 movq %rdi, %rax\n 1103: c3 retq\n 1104: 90 nop'
        self.assertEqual(machine_bytes(a),bytes.fromhex('4889f8c3'))
        with self.assertRaises(ValueError): machine_bytes(a.replace('movq','callq'))
        with self.assertRaises(ValueError): machine_bytes(a.replace('retq','nop'))
    def test_no_cherry_picking(self):
        good={'status':'PASS','samples':[1.2]*21}
        bad={'status':'PASS','samples':[0.5]*21}
        self.assertEqual(aggregate([good]*8)['verdict'],'PASS')
        self.assertEqual(aggregate([good]*7+[bad])['verdict'],'FAIL')
        self.assertEqual(aggregate([good]*7)['verdict'],'ABSTAIN')
        self.assertEqual(aggregate([good]*7+[{'status':'ABSTAIN_NOISE'}])['verdict'],'ABSTAIN')
    def test_invalid_timing(self):
        for values in ([],[0],[float('nan')]):
            with self.assertRaises(ValueError): interval(values)
