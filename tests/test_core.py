import itertools
import unittest
import numpy as np
import torch
torch.set_num_threads(2)
from src.model import Model
from src.inference import guide,decode,sample
from src.data import collate

class Checks(unittest.TestCase):
    def test_projection(self):
        p=torch.tensor([[.6,.4,.6]]); w=torch.tensor([[0.,0,1],[0,0,0],[1,0,0]])
        q=guide(p,w,torch.ones_like(p,dtype=torch.bool),.5)
        torch.testing.assert_close(q.sum(),p.sum())
        self.assertLess(float((q@w*q).sum()),float((p@w*p).sum()))
        torch.testing.assert_close(guide(p,w,torch.tensor([[True,False,False]])),p)

    def test_decode(self):
        p=np.array([.9,.8,.7,.3]); w=np.zeros((4,4)); w[0,1]=w[1,0]=1
        y,status=decode(p,2,w,2.,10.)
        s=np.log(p/(1-p)); objective=lambda z:s@z-z@w@z
        options=[np.array(z) for z in itertools.product([0,1],repeat=4) if sum(z)==2]
        self.assertAlmostEqual(objective(y),max(map(objective,options)),places=6)
        self.assertEqual(status,'optimal')

    def test_model(self):
        torch.manual_seed(3)
        m=Model([5,4,4],np.arange(4)[:,None].repeat(4,1),4,dim=8,heads=2,layers=1,dropout=0,steps=3)
        b=collate([([([1],[]),([],[2])],torch.tensor([1.,0,1,0]),0,1)])
        loss,_,_=m.loss(b); loss.backward(); self.assertTrue(torch.isfinite(loss))
        m.eval(); p,k=sample(m,b,torch.zeros(4,4)); self.assertTrue(torch.isfinite(p).all())
        h=m.context(b); b['y']=1-b['y']; torch.testing.assert_close(h,m.context(b))
        # Reorder every identity-dependent input; no position embedding is allowed.
        import copy
        other=copy.deepcopy(m); order=torch.tensor([2,0,3,1])
        with torch.no_grad():
            other.drug.weight.copy_(m.drug.weight[order]); other.atc.copy_(m.atc[order])
        x=torch.tensor([[0,1,2,2]]); t=torch.tensor([2])
        torch.testing.assert_close(m.denoise(x,t,h)[:,order],other.denoise(x[:,order],t,h))

if __name__=='__main__': unittest.main()
