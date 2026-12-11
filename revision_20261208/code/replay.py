"""Recompute the 600 withheld segmentations from the saved states."""
from train import *
if __name__=='__main__':
    X,_,crop=dataset()
    for k in models:
        net=Net(k).to('cuda',memory_format=fmt)
        net.load_state_dict(torch.load(D/'models'/(k+'.pt'),weights_only=True,map_location='cuda'))
        net.eval()
        with np.load(D/'predictions'/(k+'.npz')) as pred,torch.no_grad():
            assert set(pred.files)==set(ids[160:])
            for i in range(160,260,4):
                res=net(X[i:i+4]).argmax(1).byte().cpu().numpy()
                for a in range(4):
                    assert np.array_equal(res[a][crop[i+a]],pred[ids[i+a]])
        print(k,'100 matched',flush=True)
