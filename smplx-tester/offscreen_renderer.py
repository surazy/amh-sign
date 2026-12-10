"""Offscreen Windows OpenGL renderer for the tester's fixed comparison camera."""
import ctypes as ct
from ctypes import wintypes as wt
import numpy as np


class PixelFormat(ct.Structure):
    _fields_ = ([("size", wt.WORD), ("version", wt.WORD), ("flags", wt.DWORD)]
                + [(key, ct.c_ubyte) for key in
                   "type color red rshift green gshift blue bshift alpha ashift accum ar ag ab aa depth stencil aux layer reserved".split()]
                + [(key, wt.DWORD) for key in ("mask", "visible", "damage")])


class OffscreenRenderer:
    def __init__(self, width=640, height=550):
        self.width, self.height = width, height
        self.gl = gl = ct.WinDLL("opengl32")
        user, gdi = ct.WinDLL("user32"), ct.WinDLL("gdi32")
        def bind(lib, name, result, *args):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = result, args
            return fn
        handle = ct.c_void_p
        create = bind(user,"CreateWindowExW",handle,wt.DWORD,wt.LPCWSTR,wt.LPCWSTR,wt.DWORD,
                      ct.c_int,ct.c_int,ct.c_int,ct.c_int,handle,handle,handle,handle)
        self.window = create(0,"STATIC",None,0x80000000,0,0,width,height,None,None,None,None)
        self.dc = bind(user,"GetDC",handle,handle)(self.window)
        p = PixelFormat()
        p.size, p.version, p.flags, p.color, p.depth = ct.sizeof(p), 1, 0x24, 24, 24
        fmt = bind(gdi,"ChoosePixelFormat",ct.c_int,handle,ct.POINTER(PixelFormat))(self.dc,ct.byref(p))
        ok = bind(gdi,"SetPixelFormat",wt.BOOL,handle,ct.c_int,ct.POINTER(PixelFormat))(self.dc,fmt,ct.byref(p))
        self.ctx = bind(gl,"wglCreateContext",handle,handle)(self.dc)
        active = bind(gl,"wglMakeCurrent",wt.BOOL,handle,handle)(self.dc,self.ctx)
        if not (self.window and ok and self.ctx and active):
            raise RuntimeError("Offscreen OpenGL unavailable")
        gl.glViewport(0,0,width,height)
        gl.glMatrixMode(0x1701)
        gl.glLoadIdentity()
        gl.glOrtho.argtypes = [ct.c_double]*6
        from avatar_motion import vertices
        top=vertices[:,1].max()+20/560
        gl.glOrtho(-width/1120,width/1120,top-height/560,top,-4.,4.)
        gl.glMatrixMode(0x1700); gl.glLoadIdentity()
        gl.glClearColor.argtypes=[ct.c_float]*4
        gl.glClearColor(20/255,33/255,46/255,1.)
        gl.glEnable(0x0B71)
        gl.glEnableClientState(0x8074); gl.glEnableClientState(0x8076)
        gl.glVertexPointer.argtypes=[ct.c_int,wt.UINT,ct.c_int,handle]
        gl.glColorPointer.argtypes=[ct.c_int,wt.UINT,ct.c_int,handle]
        gl.glReadPixels.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,wt.UINT,wt.UINT,handle]
        gl.glPixelStorei(0x0D05,1)
        self.image=np.empty((height,width,3),dtype=np.uint8)

    def render(self, mesh):
        from avatar_motion import faces, brow_anchors, brow_faces, brow_bary, eye_tint
        brow=(mesh[brow_anchors]*brow_bary[:,:,None]).sum(axis=1)
        brow[:,2]+=.00035
        tri=mesh[faces]
        norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        visible=norm[:,2]>0
        norm=norm[visible]
        shade=np.clip((norm@[-.35,.5,.79])/np.maximum(np.linalg.norm(norm,axis=1),1e-12),0,1)
        colors=((np.array([61,91,104])+shade[:,None]*[147,143,135])*eye_tint[visible]).astype(np.uint8)
        colors=np.repeat(np.vstack((colors,np.tile(np.uint8([78,91,94]),(len(brow_faces),1)))),3,axis=0)
        points=np.ascontiguousarray(np.concatenate((tri[visible],brow[brow_faces])),dtype=np.float32)
        gl=self.gl
        gl.glClear(0x4100)
        gl.glVertexPointer(3,0x1406,0,points.ctypes.data)
        gl.glColorPointer(3,0x1401,0,colors.ctypes.data)
        gl.glDrawArrays(4,0,points.size//3)
        gl.glReadPixels(0,0,self.width,self.height,0x1907,0x1401,self.image.ctypes.data)
        return self.image[::-1].tobytes()
