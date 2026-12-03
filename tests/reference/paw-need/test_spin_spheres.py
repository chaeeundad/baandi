"""Independent brute-force periodic oracle for the diagnostic cube integrator."""
import itertools
import math
import unittest
from integrate_spin_spheres import sphere, rowmul


class SphereTest(unittest.TestCase):
    def test_skew_periodic_sphere_matches_all_voxels_and_translations(self):
        dims=[8,8,8]; voxel=[[.5,.2,.1],[.1,.6,.1],[.1,.2,.7]]
        cell=[[x*n for x in row] for n,row in zip(dims,voxel)]
        values=[math.sin(i*.13) for i in range(512)]
        center=[.03,.04,.02]; radius=.8
        expected=[]
        for i,j,k in itertools.product(range(8),repeat=3):
            point=rowmul([i,j,k],voxel)
            inside=False
            for image in itertools.product([-1,0,1],repeat=3):
                shift=rowmul(image,cell)
                delta=[point[a]+shift[a]-center[a] for a in range(3)]
                if sum(x*x for x in delta)<=radius**2: inside=True
            if inside: expected.append((i*8+j)*8+k)
        # Independent scalar triple product for voxel volume.
        a,b,c=voxel
        dv=abs(a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]))
        want=math.fsum(values[i] for i in expected)*dv
        for shift in ([0,0,0],cell[0],[-x for x in cell[1]]):
            got,count=sphere(values,dims,voxel,[0,0,0],[x+y for x,y in zip(center,shift)],radius)
            self.assertEqual(count,len(expected));self.assertAlmostEqual(got,want,places=14)

    def test_overlapping_images_rejected(self):
        with self.assertRaises(ValueError):
            sphere([1.]*8,[2]*3,[[1,0,0],[0,1,0],[0,0,1]],[0]*3,[0]*3,3.)

if __name__=='__main__': unittest.main()
