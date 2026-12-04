"""CPU authentication of clipped equivalence and historical C weighted loss."""
import torch
import campaign as x
from experiments.dual_weight_v1.losses import components,dual_loss

def main():
    torch.set_num_threads(2)
    n='witness'
    weights=[torch.tensor([[.15,.20],[.45,.78]]),torch.tensor([[.6,.72],[.08,.07]]),torch.tensor([[.001,.9],[.3,.4]])]
    orig={i+1:{n:w} for i,w in enumerate(weights)}
    d,_,_=x.combine(orig,2,n,'D',(2,2),(2,2))
    e,_,_=x.combine(orig,2,n,'E',(2,2),(2,2))
    assert torch.equal(d,e)
    d,_,_=x.combine(orig,3,n,'D',(2,2),(2,2))
    e,_,_=x.combine(orig,3,n,'E',(2,2),(2,2))
    assert not torch.equal(d,e)
    sr,lr,_=x.combine(orig,3,n,'C',(2,2),(2,2))
    assert torch.equal(lr,1-x.c.maps.native_average(orig,2,n))
    image=torch.arange(12).reshape(3,2,2).float()/12;target=image.flip(-1)
    loss,values=dual_loss(image,target,image,target,sr,lr)
    s1,s2=components(image,target,sr)
    l1,l2=components(image,target,lr)
    for v,e in zip(values,(s1,l1,s2,l2)): torch.testing.assert_close(v,e)
    torch.testing.assert_close(loss,.8*(.4*s1+.6*l1)+.2*(1-(.4*s2+.6*l2)))
    expected_sr=torch.stack(weights).mean(0)
    for arm in ('A','B','C','D','E'):
        actual_sr,actual_lr,_=x.combine(orig,3,n,arm,(2,2),(2,2))
        expected={
            'A':weights[-1], 'B':expected_sr, 'C':expected_sr,
            'D':(torch.stack(weights[:2]).mean(0)+weights[-1]).clamp(0,1),
            'E':torch.stack(weights).sum(0).clamp(0,1),
        }
        torch.testing.assert_close(actual_sr,expected[arm])
        torch.testing.assert_close(actual_lr,lr if arm=='C' else torch.ones_like(lr))
    print('Verified A–E SR maps, D/E sharing, and C weighted LR L1 and SSIM.')

if __name__=='__main__':main()
