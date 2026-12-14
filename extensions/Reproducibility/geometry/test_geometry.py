"""Analytic controls and brute-force sampling independent of sparse bounding logic."""
import unittest

import numpy as np
from scipy.ndimage import affine_transform
from scipy.special import expit

from sample import sample_fields
from score import as_mask, clipped_dice, counts, dice, midpoint, strict


class Geometry(unittest.TestCase):
    def test_translation_and_rotation(self):
        cell = np.ones((1,1,1),bool)
        a = np.eye(4)
        for x in [0.,.25,.5,1.,1.5]:
            b = a.copy()
            b[0,3] = x
            for val in [clipped_dice(cell,a,cell,b), midpoint(cell,b,cell,a,8)]:
                self.assertAlmostEqual(val,max(1-x,0),places=12)
        b = a.copy()
        b[:2,:2] = np.array([[1,-1],[1,1]])/np.sqrt(2)
        self.assertAlmostEqual(clipped_dice(cell,a,cell,b),2*np.sqrt(2)-2,places=12)

    def test_outside_and_support(self):
        a,b = np.eye(4), np.eye(4)
        b[0,3] = -1.5
        z = np.ones((2,1,1))
        pts = sample_fields(z,expit(z),a,b)["near"]
        self.assertEqual(counts(pts,z>0),(2,0,2))
        copy,grid = as_mask(pts,a)
        self.assertAlmostEqual(clipped_dice(z>0,b,copy,grid),.75)
        self.assertEqual(dice(0,0,0),1)
        self.assertEqual(dice(0,3,0),0)
        self.assertFalse(strict(.0050000001,-.006))
        self.assertTrue(strict(-.006,.006))

    def test_affine_sampling(self):
        rng = np.random.default_rng(23846)
        start = np.full(3,-15)
        for trial in range(14):
            a = np.eye(4)
            a[:3,:3] += rng.normal(0,.065,(3,3))
            a[:3,3] = rng.normal(0,1,3)
            w = np.diag([1.4,1.6,1.8,1.])
            z = rng.normal(0,2,(6,5,4)) if trial else np.full((6,5,4),-2.)
            p = expit(z)
            sparse = sample_fields(z,p,a,w)
            m = np.linalg.inv(w) @ a
            m[:3,3] += m[:3,:3] @ start
            def full(x,k,mode):
                return affine_transform(x,m,output_shape=(40,40,40),order=k,mode=mode,prefilter=False)
            valid = full(np.ones_like(z),0,"grid-constant")>0
            for key,x,t,k in [("near",z,0,0),("prob",p,.5,1),("logit",z,0,1)]:
                expected = np.argwhere((full(x,k,"nearest")>=t)&valid)+start
                np.testing.assert_array_equal(sparse[key],expected)


if __name__=="__main__":
    unittest.main()
