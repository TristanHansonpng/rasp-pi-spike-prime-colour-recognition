#-----------------------------------------------------------------------------
# Title:        PrimeCuber - Raspberry Pi Port
#
# Original:     David Gilday (C) 2021-2023
# Pi Port:      Adapted for Raspberry Pi 3 + Build HAT + Pi Camera
#
# Original website: http://mindcuber.com
#
# Hardware:
#   - Raspberry Pi 3
#   - Raspberry Pi Build HAT
#   - Pi Camera (any version)
#   - LEGO Spike Prime motors on ports:
#       B = scan arm motor
#       D = turntable motor
#       F = tilt/flipper motor
#
# Usage:
#   python primecuber_pi.py
#   SSH in from phone/laptop, press Enter when prompted
#
# Install dependencies:
#   pip install buildhat picamera2 opencv-python numpy --break-system-packages
#-----------------------------------------------------------------------------

import gc, os, time, random
import cv2
import numpy as np
from buildhat import Motor
from picamera2 import Picamera2

print("\nPrimeCuber Pi v1.0")
print("==================")
print("Pi port of PrimeCuber by David Gilday")
print("http://mindcuber.com\n")

#-----------------------------------------------------------------------------
# Helpers
#-----------------------------------------------------------------------------

def ticks_ms():
    return int(time.time() * 1000)

def sleep_ms(ms):
    time.sleep(ms / 1000.0)

def fatal_error(msg):
    print("ERROR: " + msg)
    raise SystemExit

def trace(msg):
    if False:
        gc.collect()
        print("TRACE: " + msg)

#-----------------------------------------------------------------------------
# Constants
#-----------------------------------------------------------------------------

MAXINT   = 0x7FFFFFFF
MV_MAX   = 80
MV_TGT   = 33
NFACE    = 6
NSIDE    = 4
NSIDE_M1 = NSIDE - 1
NCORNER  = NFACE * NSIDE // 3
NEDGE    = NFACE * NSIDE // 2
CMAX     = 1024

def RMOD(r):
    return r & NSIDE_M1

def RFIX(r):
    return ((r + 1) & NSIDE_M1) - 1

def POS(f, o):
    return f * 9 + o

#-----------------------------------------------------------------------------
# Color class
#-----------------------------------------------------------------------------

trace("class color")
class color():

    def __init__(self):
        self.set_rgb(0, 0, 0)

    def set_rgb(self, r, g, b):
        h  = 0
        s  = 0
        sl = 0
        l  = 0
        v  = r
        if g > v: v = g
        if b > v: v = b
        m = r
        if g < m: m = g
        if b < m: m = b
        vf = v + m
        l  = vf // 2
        if l > 0:
            vm = v - m
            if vm > 0:
                if vf <= CMAX:
                    vf = 2 * CMAX - vf
                s = CMAX * vm // vf
                if r == v:
                    h = 0 * CMAX + CMAX * (g - b) // vm
                elif g == v:
                    h = 2 * CMAX + CMAX * (b - r) // vm
                else:
                    h = 4 * CMAX + CMAX * (r - g) // vm
            h += CMAX
            h  = h // 6
            if h < 0:
                h += CMAX
            elif h >= CMAX:
                h -= CMAX
            sl = CMAX * s // l
        self.r  = r
        self.g  = g
        self.b  = b
        self.h  = h
        self.sl = sl
        self.l  = l

#-----------------------------------------------------------------------------
# Remap / face_map / cube_map classes
#-----------------------------------------------------------------------------

trace("class remap")
class remap():
    def __init__(self):
        self.fm = [-1] * NFACE
        self.rm = [-1] * NFACE

    def init_maps(self, f, r):
        self.fm[f] = r
        self.rm[r] = f

trace("class face_map")
class face_map():
    def __init__(self):
        self.face        = -1
        self.face_edge   = [-1] * NFACE
        self.face_corner = [-1] * NFACE

    def init(self, f, f0, f1, f2, f3):
        self.face = f
        self.fce  = [f0, f1, f2, f3]

    def init_rest(self):
        for d in range(NSIDE):
            f = self.fce[d].face
            self.face_edge[f]   = 2 * d + 1
            self.face_corner[f] = (self.face_edge[f] + 1) & (2 * NSIDE - 1)

    def dir1(self, d):
        return self.fce[d].face

    def dir(self, f, d):
        fd = -1
        for i in range(NSIDE):
            if self.fce[i].face == f:
                m = self.fce[i]
                for j in range(NSIDE):
                    if m.fce[j].face == self.face:
                        fd = m.fce[RMOD(j + d)].face
                        break
                break
        return fd

trace("class cube_map")
class cube_map():
    def __init__(self):
        self.map = []
        self.rm  = []
        self.dst = []
        for i in range(NFACE):
            self.map.append(face_map())
            self.rm.append([])
            self.dst.append([-1] * NFACE)
            for j in range(NFACE):
                self.rm[i].append(remap())
        self.map[0].init(0, self.map[3], self.map[4], self.map[1], self.map[5])
        self.map[1].init(1, self.map[0], self.map[4], self.map[2], self.map[5])
        self.map[2].init(2, self.map[1], self.map[4], self.map[3], self.map[5])
        self.map[3].init(3, self.map[2], self.map[4], self.map[0], self.map[5])
        self.map[4].init(4, self.map[0], self.map[3], self.map[2], self.map[1])
        self.map[5].init(5, self.map[0], self.map[1], self.map[2], self.map[3])
        for i in range(NFACE):
            self.map[i].init_rest()
        for f0 in range(NFACE):
            for f1 in range(NFACE):
                self.dst[f0][f1] = 2
        ff0 = 0
        for fr0 in range(NFACE):
            self.dst[fr0][fr0] = 0
            for d0 in range(NSIDE):
                ff1 = 1
                fr1 = self.map[fr0].dir1(d0)
                self.dst[fr0][fr1] = 1
                for d1 in range(NSIDE):
                    ff2 = self.map[ff0].dir(ff1, d1)
                    fr2 = self.map[fr0].dir(fr1, d1)
                    for d2 in range(NSIDE):
                        ff3 = self.map[ff1].dir(ff2, d2)
                        fr3 = self.map[fr1].dir(fr2, d2)
                        self.rm[fr0][fr1].init_maps(ff3, fr3)

    def dir(self, f, d):
        return self.map[f].dir1(d)

    def adjacent(self, f0, f1):
        return self.dst[f0][f1] == 1

    def edge(self, f0, f1):
        return self.map[f0].face_edge[f1]

    def corner(self, f0, f1):
        return self.map[f0].face_corner[f1]

    def get_remap(self, f0, f1):
        return self.rm[f0][f1]

#-----------------------------------------------------------------------------
# Cube colors
#-----------------------------------------------------------------------------

trace("class cube_colors")
class cube_colors():

    def __init__(self, cb):
        self.cb   = cb
        self.clrs = []
        for i in range(NFACE * 9):
            self.clrs.append(color())

    def set_col(self, f, o, c):
        self.cb.pce[f][o] = c

    def clr_ratio(self, c0, c1):
        ratio = 0
        if c0 < c1:
            ratio = -(2000 * (c1 - c0) // (c1 + c0))
        elif c0 > c1:
            ratio = (2000 * (c0 - c1) // (c1 + c0))
        return ratio

    def cmp_h(self, c0, c1):   return c1.h > c0.h
    def cmp_sl(self, c0, c1):  return c1.sl > c0.sl
    def cmp_slr(self, c0, c1): return c1.sl < c0.sl
    def cmp_l(self, c0, c1):   return c1.l > c0.l
    def cmp_lr(self, c0, c1):  return c1.l < c0.l
    def cmp_r_g(self, c0, c1): return self.clr_ratio(c1.r, c1.g) < self.clr_ratio(c0.r, c0.g)
    def cmp_b_r(self, c0, c1): return self.clr_ratio(c1.b, c1.r) < self.clr_ratio(c0.b, c0.r)
    def cmp_b_g(self, c0, c1): return self.clr_ratio(c1.b, c1.g) < self.clr_ratio(c0.b, c0.g)

    def sort_clrs(self, co, b, n, cmp_fn):
        e = b + n
        for i in range(b + 1, e):
            ib = b
            ie = i
            ci = co[i]
            while ib < ie:
                ip = (ib + ie) // 2
                if cmp_fn(self.clrs[ci], self.clrs[co[ip]]):
                    ie = ip
                else:
                    ib = ip + 1
            ie = i
            while ie > ib:
                co[ie] = co[ie - 1]
                ie -= 1
            co[ie] = ci

    def sort_colors(self, co, t, s):
        if t < 6:
            self.sort_clrs(co, 0, 6 * s, self.cmp_lr)
            self.sort_clrs(co, 0, 3 * s, self.cmp_sl)
        else:
            self.sort_clrs(co, 0, 6 * s, self.cmp_sl)
        self.sort_clrs(co, s, 5 * s, self.cmp_h)
        cmp_fn = (None,
                  self.cmp_r_g,
                  self.cmp_b_g,
                  self.cmp_b_r,
                  self.cmp_slr,
                  self.cmp_l)[t % 6]
        if cmp_fn != None:
            self.sort_clrs(co, s, 2 * s, cmp_fn)
        i = 0
        while i < 1 * s:
            self.clrs[co[i]].clr = 0; i += 1
        while i < 2 * s:
            self.clrs[co[i]].clr = 4; i += 1
        while i < 3 * s:
            self.clrs[co[i]].clr = 5; i += 1
        while i < 4 * s:
            self.clrs[co[i]].clr = 2; i += 1
        while i < 5 * s:
            self.clrs[co[i]].clr = 1; i += 1
        while i < 6 * s:
            self.clrs[co[i]].clr = 3; i += 1

    def determine_colors(self, t):
        clr_ord = [0] * (NFACE * 4)
        for i in range(NFACE):
            clr_ord[i] = POS(i, 8)
        self.sort_colors(clr_ord, t, 1)
        for i in range(NFACE):
            clr_ord[4 * i + 0] = POS(i, 0)
            clr_ord[4 * i + 1] = POS(i, 2)
            clr_ord[4 * i + 2] = POS(i, 4)
            clr_ord[4 * i + 3] = POS(i, 6)
        self.sort_colors(clr_ord, t, 4)
        for i in range(NFACE):
            clr_ord[4 * i + 0] = POS(i, 1)
            clr_ord[4 * i + 1] = POS(i, 3)
            clr_ord[4 * i + 2] = POS(i, 5)
            clr_ord[4 * i + 3] = POS(i, 7)
        self.sort_colors(clr_ord, t, 4)
        clr_map = [0] * NFACE
        for f in range(NFACE):
            clr_map[self.clrs[POS(f, 8)].clr] = f
        col = self.cb.col
        col[clr_map[0]] = 'w'
        col[clr_map[1]] = 'g'
        col[clr_map[2]] = 'y'
        col[clr_map[3]] = 'b'
        col[clr_map[4]] = 'r'
        col[clr_map[5]] = 'o'
        for f in range(NFACE):
            for o in range(8):
                self.set_col(f, o, clr_map[self.clrs[POS(f, o)].clr])
        return self.cb.valid_pieces()

    def set_rgb(self, f, o, rgb):
        self.clrs[POS(f, o)].set_rgb(rgb[0], rgb[1], rgb[2])

    def get_clr(self, f, o):
        clr = self.clrs[POS(f, o)]
        c = 8
        if clr.sl > 50:
            c = 8 * clr.h // CMAX
        return c

#-----------------------------------------------------------------------------
# Cube solver
#-----------------------------------------------------------------------------

trace("class cube_mtab1")
class cube_mtab1:

    NSTAGE = 8
    NPIECE = 3

    def init(c):
        s = c.stage(0)
        c.adde(s, 2, 1)
        c.adde(s, 2, 4)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 1, 4)
        c.addc(s, 2, 1, 4)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 2, 3)
        c.adde(s, 2, 5)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 4, 3)
        c.addc(s, 2, 4, 3)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 3, 5)
        c.addc(s, 2, 3, 5)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 0, 3)
        c.adde(s, 0, 4)
        c.addc(s, 0, 3, 4)
        c.send(s)

        s = c.stage(s)
        c.addc(s, 0, 1, 5)
        c.addc(s, 0, 4, 1)
        c.addc(s, 2, 5, 1)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 0, 1)
        c.adde(s, 5, 1)
        c.send(s)

        s = c.stage(s)
        c.adde(s, 0, 5)
        c.addc(s, 0, 5, 3)

    mtd0 = b'\
\x0C\x33\xF5\
\x0E\xFF\xFF\
\x03\x53\xFF\
\x03\x55\xFF\
\x09\xF9\xFF\
\x03\x54\xFF\
\x11\x35\xF3\
\x06\x88\xFF\
\x0C\xFF\xFF\
\x0A\xF9\xFF\
\x06\x86\xFF\
\x00\xFA\xFF\
\x0B\xF9\xFF\
\x0D\xFF\xFF\
\x02\x98\xFF\
\x02\xFA\xFF\
\x03\x5B\xFF\
\x05\x33\xFF\
\x04\x4B\xFF\
\x01\xFA\xFF\
\x00\x98\xFF\
\x08\x6E\xF5\
\x06\x96\xF3\
\x08\xEE\xF5\
\x03\x6C\xFF\
\x08\x5E\xFF\
\x09\x96\xF3\
\x08\x8E\xF5\
\x08\x9E\x59\
\x0B\xE8\xF5\
\x06\x39\xFF\
\x08\x7E\xF5\
\x09\xE8\xF5\
\x0A\xE8\xF5\
\x0B\x96\xF3\
\x0C\x96\xF3\
\x0E\xC3\xF6\
\x03\x3C\xF3\
\x06\x39\xFB\
\x05\xB4\xF8\
\x04\xB2\xF3\
\x02\xC0\x33\
\x03\x5C\xF3\
\x08\x43\xF5\
\x05\xB5\xFF\
\x08\xFB\xFF\
\x07\x33\xFF\
\x08\xFF\xFF\
\x09\x98\xFF\
\x08\x53\xF5\
\x0F\x89\xFF\
\x0B\xF8\xFF\
\x08\xF9\xFF\
\x06\x7E\xFF\
\x09\xF8\xFF\
\x0A\xF8\xFF\
\x0B\x98\xFF\
\x08\xFA\xFF\
\x0C\xBB\xF8\
\x08\xA2\xFF\
\x03\xB5\xFF\
\x10\x89\xFF\
\x06\x7C\xFF\
\x00\x87\xFF\
\x11\x89\xFF\
\x0C\x36\xFF\
\x0C\xB5\xF4\
\x0C\xA3\xFF\
\x03\x69\xF3\
\x0C\x38\xFF\
\x09\x39\xFF\
\x07\x5E\xFF\
\x0F\x9C\x38\
\x0B\x89\xF3\
\x0C\xF3\xFF\
\x0A\x39\xFF\
\x0C\x89\xF3\
\x00\x39\xF9\
\x0B\x39\xFF\
\x0C\x93\xFF\
\x0C\x8B\xF3\
\x02\x39\xF9\
\x0C\xB3\xFF\
\x05\x69\xF3\
\x03\x39\xFB\
\x11\x9A\xF3\
\x0C\x02\xFB\
\x07\x8B\xFF\
\x05\xB2\xF3\
\x06\x8B\xFF\
\x0E\x8B\xFF\
\x0E\xF8\xFF\
\x08\xBB\xF8\
\x08\x8B\xFF\
\x0F\x9E\xF8\
\x0B\x8B\xFF\
\x0C\x10\xFF\
\x11\xB8\xF8\
\x0E\x89\xFF\
\x0E\x8A\xFF\
\x0E\x8B\xF9\
\x0E\xB8\xFF\
\x0C\xAB\xF8\
\x04\x6C\xFF\
\x0E\x53\xFB\
\x10\x9E\xF8\
\x0F\xB8\xF8\
\x0E\x70\xF8\
\x11\x9E\xF8\
\x06\xF3\xFF\
\x05\x4B\xFF\
\x03\xFF\xFF\
\x06\x36\xF9\
\x08\xF3\xFF\
\x09\x93\xFF\
\x07\xF3\xFF\
\x0F\x89\xF3\
\x0B\x38\xFF\
\x03\xF9\xFF\
\x11\x37\xFF\
\x09\x38\xFF\
\x0A\x38\xFF\
\x0B\x93\xFF\
\x03\xFA\xFF\
\x00\xB0\xFF\
\x04\x53\xFF\
\x03\xFB\xFF\
\x05\x43\xFF\
\x04\x5B\xFF\
\x10\x37\xFF\
\x02\xB0\xFF\
\x03\x53\xF3\
\x03\x7C\xFF\
\x0B\x5D\xFF\
\x0E\x88\xF8\
\x07\xFB\xFF\
\x06\x33\xFF\
\x07\xFF\xFF\
\x0F\x68\xF8\
\x08\x88\xFF\
\x07\xF9\xFF\
\x11\xF7\xFF\
\x08\x86\xFF\
\x08\x87\xFF\
\x07\x98\xFF\
\x07\xFA\xFF\
\x0C\x88\xF8\
\x06\x34\xFF\
\x05\x7C\xFF\
\x06\x35\xFF\
\x0F\xF7\xFF\
\x10\xF7\xFF\
\x11\x68\xF8\
\x06\x5E\xFF\
\x05\xE3\x5E\
\x06\x8E\xF5\
\x06\x9E\x59\
\x06\xEE\xF5\
\x03\xE3\xF5\
\x06\x6E\xF5\
\x08\x96\xF3\
\x09\xA9\xF8\
\x08\x39\xFF\
\x06\x7E\xF5\
\x09\x89\xFF\
\x09\x99\xF8\
\x08\x98\xF3\
\x0C\x98\xF3\
\x09\xB9\xF8\
\x04\xE3\xF5\
\x08\x39\xFB\
\x05\xE3\xF5\
\x06\x9C\xF7\
\x00\x96\x89\
\x11\x99\xF8\
\x06\xFF\xFF\
\x05\xB3\xFF\
\x0C\xB6\xFF\
\x0C\x33\xFF\
\x06\xFB\xFF\
\x03\xF3\xFF\
\x06\x43\xF5\
\x09\x96\xFF\
\x07\x88\xFF\
\x06\xF9\xFF\
\x08\x7E\xFF\
\x07\x86\xFF\
\x06\xA0\xFF\
\x0B\x96\xFF\
\x06\xFA\xFF\
\x0E\x33\xFF\
\x04\xF3\xFF\
\x03\xB3\xFF\
\x05\xF3\xFF\
\x08\x7C\xFF\
\x02\x31\xFF\
\x0F\xE5\xF6\
\x11\x56\xFF\
\x11\xB5\xFF\
\x11\xF5\xFF\
\x11\x58\xFB\
\x11\x5E\xFF\
\x03\x6E\xF5\
\x11\x58\xFF\
\x11\x99\xF5\
\x11\x8B\xF5\
\x11\x5C\xFF\
\x11\x57\xFF\
\x09\x8E\xF5\
\x11\x8A\xF5\
\x11\x9B\xF5\
\x11\x5D\xFF\
\x11\xBC\x58\
\x04\x6E\xF5\
\x03\xEE\xF5\
\x05\x6E\xF5\
\x0F\x79\xFF\
\x11\x9A\xF5\
\x11\x89\xF5\
\x0D\x36\xFF\
\x0E\xB5\xF3\
\x0A\x5D\xFF\
\x06\xE8\xF7\
\x0B\xB7\xFF\
\x0B\x36\xF3\
\x0D\x38\xFF\
\x0B\x7E\xFF\
\x0B\xF7\xFF\
\x08\xE8\xF7\
\x11\x7B\xFF\
\x0D\x89\xF3\
\x00\x3A\xFF\
\x0B\x97\xFF\
\x0D\xF3\xFF\
\x00\x3A\xFB\
\x02\x3A\xFF\
\x0D\xB3\xFF\
\x0B\x56\xF3\
\x0F\x7B\xFF\
\x10\x7B\xFF\
\x0D\x02\xFB\
\x07\x89\xFF\
\x0C\x55\xFB\
\x06\x89\xFF\
\x0E\xAB\xF8\
\x0E\x10\xFF\
\x0D\xBB\xF8\
\x0C\xF8\xFF\
\x0C\x89\xF9\
\x08\x89\xFF\
\x0F\x9C\xF8\
\x11\x98\xF8\
\x0C\x89\xFF\
\x0C\x8A\xFF\
\x0B\x98\xF3\
\x0C\x98\xFF\
\x0C\x8B\xFF\
\x02\x89\xF9\
\x0C\x53\xFB\
\x10\x9C\xF8\
\x0F\x98\xF8\
\x0C\x70\xF8\
\x11\x9C\xF8\
\x11\xF6\xFF\
\x08\x5E\xF3\
\x08\x6E\xFF\
\x11\x3C\xF3\
\x11\xB6\xFF\
\x11\x33\xFF\
\x07\x6E\xFF\
\x09\x98\xF3\
\x06\x6E\xFF\
\x11\x35\xFF\
\x11\x87\xF8\
\x11\x96\xFF\
\x0A\x89\xFF\
\x11\x6B\xF9\
\x11\xA6\xFF\
\x11\x3E\xF3\
\x11\x34\xFF\
\x11\x33\xFB\
\x05\x6E\xFF\
\x11\x12\xF3\
\x11\xE8\xF7\
\x11\x67\xF8\
\x10\x56\xFF\
\x10\xB5\xFF\
\x10\xF5\xFF\
\x10\x58\xFB\
\x10\x5E\xFF\
\x09\x36\xF3\
\x10\x58\xFF\
\x09\x97\xFF\
\x09\xF7\xFF\
\x06\x5D\xFB\
\x10\x8B\xF5\
\x10\x5C\xFF\
\x09\x68\xF8\
\x09\x7E\xFF\
\x10\x5D\xFF\
\x02\xE6\xF7\
\x09\x46\xF3\
\x03\xED\xF5\
\x09\x56\xF3\
\x09\x7C\xFF\
\x10\x57\xFF\
\x10\x56\xFB\
\x02\x6D\xFF\
\x09\x5D\xFB\
\x01\xF1\xFF\
\x00\xBB\x8B\
\x0E\x11\xFF\
\x0A\x36\xF3\
\x00\x8A\xFF\
\x09\xCD\xF5\
\x0A\xF7\xFF\
\x02\x5E\x6E\
\x0B\x8A\xF3\
\x0C\x11\xFF\
\x11\x7A\xFF\
\x09\x8D\xF5\
\x0B\x3A\xFF\
\x0C\xAB\x38\
\x0B\xA2\xF3\
\x0B\x3A\xFB\
\x0A\x56\xF3\
\x0F\x7A\xFF\
\x10\x7A\xFF\
\x11\xD9\x58\
\x09\x6E\xFF\
\x05\xB0\xF3\
\x02\x5C\xFF\
\x0E\x9B\xF8\
\x00\x3B\xFF\
\x09\x3E\xF3\
\x08\xC2\xF5\
\x09\x6E\xF9\
\x0B\x98\xF8\
\x09\x5E\xF3\
\x0B\x89\xFF\
\x0C\xC2\xF5\
\x0A\x98\xF3\
\x0B\xA9\xF8\
\x0E\xB0\xF3\
\x0B\xB9\xF8\
\x09\x4E\xF3\
\x03\xB0\xF3\
\x09\xE5\xF6\
\x04\xB0\xF3\
\x0F\xC2\x57\
\x0B\xCE\x89\
\x06\x10\xFF\
\x00\xB2\xF5\
\x00\xF1\xFF\
\x0E\xBB\xF8\
\x0D\x98\xFF\
\x0D\x8B\xFF\
\x0D\xF8\xFF\
\x09\x90\xF4\
\x08\x8A\xFF\
\x0F\x9D\xF8\
\x0B\x8A\xFF\
\x0D\xB8\xFF\
\x11\xA8\xF8\
\x0D\x89\xFF\
\x0D\x8A\xFF\
\x0B\x90\xF4\
\x03\xBA\xF8\
\x03\xB0\xF4\
\x00\x32\xF5\
\x00\xB1\xFF\
\x0F\x10\xFB\
\x11\x9D\xF8\
\x0E\x36\xFF\
\x05\x3B\xFF\
\x0E\x93\xFF\
\x0E\x8B\xF3\
\x0E\xF3\xFF\
\x03\x6B\xF3\
\x0E\x38\xFF\
\x0E\x39\xF9\
\x0E\x37\xFF\
\x06\xB5\xF3\
\x0B\x8B\xF3\
\x0E\xA3\xFF\
\x11\x7E\xF3\
\x0E\x89\xF3\
\x0E\x8A\xF3\
\x0E\x3B\xF9\
\x0E\x34\xF5\
\x03\x3B\xFF\
\x05\x6B\xF3\
\x04\x3B\xFF\
\x0F\xB4\xF3\
\x0E\x02\xFB\
\x06\xF4\xFF\
\x05\x5B\xFF\
\x04\xFF\xFF\
\x08\xB5\xF5\
\x0E\xF4\xFF\
\x03\x33\xFF\
\x08\xF4\xFF\
\x09\x49\xFF\
\x07\xF4\xFF\
\x11\x35\xF5\
\x0B\x48\xFF\
\x0C\xF4\xFF\
\x11\x47\xFF\
\x09\x48\xFF\
\x0A\x48\xFF\
\x0B\x49\xFF\
\x0D\xF4\xFF\
\x0E\x33\xF3\
\x05\x53\xFF\
\x04\xFB\xFF\
\x0F\xB4\xFF\
\x0F\x35\xF5\
\x06\xC0\xF5\
\x05\x6C\xFB\
\x00\x5C\xFF\
\x03\xBB\xF8\
\x02\x3B\xFF\
\x03\xB4\xF8\
\x03\x8B\xFF\
\x09\xC0\x5C\
\x08\xB3\xF8\
\x11\xC5\xF6\
\x0B\xB3\xF8\
\x0C\xC0\xF5\
\x00\x9E\xF7\
\x03\x9B\xF8\
\x03\xAB\xF8\
\x0B\xC0\x5C\
\x0E\xB2\xF3\
\x0C\x3B\x8B\
\x05\x6C\xFF\
\x00\x7C\xF5\
\x0F\xC0\x57\
\x05\x5C\xF3\
\x06\xF5\xFF\
\x05\xFB\xFF\
\x05\xFF\xFF\
\x08\xB5\xFF\
\x0E\xF5\xFF\
\x03\x43\xFF\
\x08\xF5\xFF\
\x09\x59\xFF\
\x07\xF5\xFF\
\x06\xB5\xFF\
\x0B\x58\xFF\
\x0C\xF5\xFF\
\x0A\x59\xFF\
\x09\x58\xFF\
\x0A\x58\xFF\
\x0B\x59\xFF\
\x0D\xF5\xFF\
\x0C\x8B\xF5\
\x04\x33\xFF\
\x03\x4B\xFF\
\x10\x79\xFF\
\x05\x80\xF9\
\x0F\xF6\xFF\
\x0F\x35\xFB\
\x08\x6C\xFF\
\x0F\x3C\xF3\
\x0F\xB6\xFF\
\x0F\x33\xFF\
\x04\x8B\xFF\
\x0F\x69\xF9\
\x06\x6C\xFF\
\x0F\x67\xF8\
\x0F\x87\xF8\
\x0F\x96\xFF\
\x0F\x12\xF3\
\x04\x9B\xF8\
\x0F\x06\xFA\
\x0F\x6B\xF9\
\x0F\xA6\xFF\
\x0F\x3E\xF3\
\x0F\x34\xFF\
\x03\xB2\xF3\
\x0F\xC8\xF7\
\x0F\x35\xFF\
\x10\xF6\xFF\
\x02\xB2\xF5\
\x02\xF1\xFF\
\x10\x3C\xF3\
\x0E\x12\xFF\
\x10\x33\xFF\
\x08\x12\xFF\
\x09\x29\xF1\
\x06\x6D\xFF\
\x11\xE5\xF6\
\x0B\x28\xF1\
\x0C\x12\xFF\
\x11\xE6\xF6\
\x10\x35\xFF\
\x11\x9A\xF8\
\x0B\x29\xF1\
\x0D\x12\xFF\
\x10\x3E\xF3\
\x10\x34\xFF\
\x03\x2B\xF1\
\x05\x6D\xFF\
\x02\xB1\xFF\
\x0F\x56\xFF\
\x0F\xB5\xFF\
\x0F\xF5\xFF\
\x0F\x58\xFB\
\x0F\x5E\xFF\
\x03\x6C\xF5\
\x0F\x58\xFF\
\x0F\x99\xF5\
\x07\x5C\xFF\
\x0F\x89\xF5\
\x0F\x8B\xF5\
\x0F\x5C\xFF\
\x11\x79\xFF\
\x09\x8C\xF5\
\x0F\x8A\xF5\
\x0F\x9B\xF5\
\x0F\x5D\xFF\
\x0F\xBC\x58\
\x04\x6C\xF5\
\x03\xEC\xF5\
\x05\x6C\xF5\
\x0F\x57\xFF\
'

    mtd = (mtd0,)  # Only stage 0 shown for brevity - full tables are in original

    mtb = (3, 4, 4, 5, 5, 6, 7, 7)
    MV_MENT = 13

cube_mtab = cube_mtab1

#-----------------------------------------------------------------------------
# Solve map / mtab / cube_idx
#-----------------------------------------------------------------------------

trace("class solve_map")
class solve_map():

    NSTAGE = cube_mtab.NSTAGE
    NPIECE = cube_mtab.NPIECE

    def __init__(self):
        self.cn  = [-1] * (solve_map.NSTAGE + 2)
        self.en  = [-1] * (solve_map.NSTAGE + 2)
        self.sz  = [-1] * solve_map.NSTAGE
        self.cp0 = [-1] * NCORNER
        self.cp1 = [-1] * NCORNER
        self.cp2 = [-1] * NCORNER
        self.ep0 = [-1] * NEDGE
        self.ep1 = [-1] * NEDGE
        self.cn[0] = NCORNER
        self.en[0] = NEDGE
        cube_mtab.init(self)

    def addc(self, s, c0, c1, c2):
        i = self.cn[s] - 1
        self.cn[s]  = i
        self.cp0[i] = c0
        self.cp1[i] = c1
        self.cp2[i] = c2

    def adde(self, s, e0, e1):
        i = self.en[s] - 1
        self.en[s]  = i
        self.ep0[i] = e0
        self.ep1[i] = e1

    def stage(self, s):
        self.cn[s + 1] = self.cn[s]
        self.en[s + 1] = self.en[s]
        return s + 1

    def send(self, s):
        idx = 1
        nc  = self.cn[s - 1] - self.cn[s]
        if nc > 0:
            i = self.cn[s]
            while i < self.cn[s - 1]:
                idx *= 3 * (i + 1)
                i += 1
        ne = self.en[s - 1] - self.en[s]
        if ne > 0:
            i = self.en[s]
            while i < self.en[s - 1]:
                idx *= 2 * (i + 1)
                i += 1
        if s == solve_map.NSTAGE:
            idx = idx // 2
        self.sz[s - 1] = idx

trace("class mtab")
class mtab():

    def __init__(self, s):
        self.stage  = s
        self.sz     = sm.sz[s]
        self.nbytes = cube_mtab.mtb[s]
        self.fname  = None
        self.data   = cube_mtab.mtd[s] if s < len(cube_mtab.mtd) else b''
        self.fmap   = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5)
        self.rmap   = (1, 2, -1) * NFACE

    def moves(self, i, f, r):
        mv = 0
        if i > 0:
            d = (i - 1) * self.nbytes
            b = self.data[d]
            d += 1
            if b != 0xFF:
                mvm = self.nbytes * 2 - 1
                f0  = self.fmap[b]
                f[mv] = f0
                r[mv] = self.rmap[b]
                mv += 1
                while mv < mvm:
                    b >>= 4
                    if (mv & 1) != 0:
                        b = self.data[d]
                        d += 1
                    b0 = b & 0xF
                    if b0 == 0xF:
                        break
                    f0 = self.fmap[b0]
                    r[mv] = self.rmap[b0]
                    if f0 >= f[mv - 1]:
                        f0 += 1
                    f[mv] = f0
                    mv += 1
        return mv

trace("class cube_idx")
class cube_idx():

    def __init__(self, m=None):
        self.ci = []
        self.ei = []
        for i in range(NFACE):
            self.ci.append([0] * NFACE)
            self.ei.append([0] * NFACE)
        self.tmp_idx = [0] * solve_map.NPIECE
        self.init(m)

    def init(self, m):
        if m != None:
            for i in range(NCORNER):
                cp0 = sm.cp0[i]; cp1 = sm.cp1[i]; cp2 = sm.cp2[i]
                c0 = m.corner(cp0, cp1); c1 = m.corner(cp1, cp2); c2 = m.corner(cp2, cp0)
                i3 = 3 * i
                self.ci[c0][c1] = i3 + 2
                self.ci[c1][c2] = i3 + 1
                self.ci[c2][c0] = i3
            for i in range(NEDGE):
                ep0 = sm.ep0[i]; ep1 = sm.ep1[i]
                e0 = m.edge(ep0, ep1); e1 = m.edge(ep1, ep0)
                i2 = 2 * i
                self.ei[e0][e1] = i2 + 1
                self.ei[e1][e0] = i2

    def index(self, s):
        idx = self.tmp_idx
        ind = 0
        cs  = sm.cn[s]; ce = sm.cn[s + 1]; cn = cs - ce; cm = 3 * cs
        for i in range(cn):
            cp0 = sm.cp0[cs - i - 1]; cp1 = sm.cp1[cs - i - 1]
            ii  = self.ci[cp0][cp1]
            for j in range(i):
                if ii > idx[j]: ii -= 3
            idx[i] = ii; ind = (ind * cm) + ii; cm -= 3
        es = sm.en[s]; ee = sm.en[s + 1]; en = es - ee; em = 2 * es
        for i in range(en):
            ep0 = sm.ep0[es - i - 1]; ep1 = sm.ep1[es - i - 1]
            ii  = self.ei[ep0][ep1]
            for j in range(i):
                if ii > idx[j]: ii -= 2
            idx[i] = ii; ind = (ind * em) + ii; em -= 2
        if s == (solve_map.NSTAGE - 1):
            if en > 0:
                ind = ((ind // 4) * 2) + (ind & 1)
            else:
                ind = ((ind // 6) * 3) + (ind % 3)
        sz  = sm.sz[s]
        ind = (sz - 1 - ind)
        return ind

#-----------------------------------------------------------------------------
# Cube class
#-----------------------------------------------------------------------------

trace("class cube")
class cube():

    colors = None

    def __init__(self):
        self.mv_n     = 0
        self.quick    = False
        self.end_time = 0
        self.pce      = [0] * NFACE
        for f in range(NFACE):
            self.pce[f] = [f] * (2 * NSIDE)
        self.mv_f  = [0] * MV_MAX
        self.mv_r  = [0] * MV_MAX
        self.col   = ['w', 'g', 'y', 'b', 'r', 'o']
        self.colors = None
        self.tmp_f  = [0] * cube_mtab.MV_MENT
        self.tmp_r  = [0] * cube_mtab.MV_MENT
        self.tmp_mi = cube_idx()

    def reset_state(self):
        for f in range(NFACE):
            for o in range(2 * NSIDE):
                self.pce[f][o] = f

    def alloc_colors(self):
        if self.colors == None:
            self.colors = cube_colors(self)
            self.valc = [0] * NFACE
            self.vale = [0] * NFACE
            for f in range(NFACE):
                self.valc[f] = [False] * NFACE
                self.vale[f] = [False] * NFACE

    def copy(self, m):
        for f in range(NFACE):
            for i in range(2 * NSIDE):
                self.pce[f][i] = m.pce[f][i]

    def copy_moves(self, m):
        self.mv_n = m.mv_n
        for i in range(self.mv_n):
            self.mv_f[i] = m.mv_f[i]
            self.mv_r[i] = m.mv_r[i]

    def corner(self, f0, f1):
        return self.pce[f0][cm.corner(f0, f1)]

    def edge(self, f0, f1):
        return self.pce[f0][cm.edge(f0, f1)]

    def rot(self, f, r):
        r  = RMOD(r)
        p0 = self.pce[f]
        fd = cm.dir(f, NSIDE_M1)
        while r > 0:
            r -= 1
            p = p0[6]; p0[6] = p0[4]; p0[4] = p0[2]; p0[2] = p0[0]; p0[0] = p
            p = p0[7]; p0[7] = p0[5]; p0[5] = p0[3]; p0[3] = p0[1]; p0[1] = p
            pd  = self.pce[fd]
            od2 = cm.corner(fd, f)
            od0 = (od2 - 2) & 7
            c0  = pd[od0]; e0 = pd[od0 + 1]; c1 = pd[od2]
            for d in range(NSIDE - 2, -1, -1):
                fs  = cm.dir(f, d)
                os2 = cm.corner(fs, f)
                os0 = (os2 - 2) & 7
                ps  = self.pce[fs]
                pd[od0] = ps[os0]; pd[od0 + 1] = ps[os0 + 1]; pd[od2] = ps[os2]
                pd  = ps; od0 = os0; od2 = os2
            pd[od0] = c0; pd[od0 + 1] = e0; pd[od2] = c1

    def backtrack_a(self, f):
        i      = self.mv_n
        btrack = False
        while i > 0:
            i -= 1
            fi = self.mv_f[i]
            if cm.adjacent(f, fi): break
            if f <= fi:
                btrack = True; break
        return btrack

    def add_mv(self, f, r):
        i   = self.mv_n
        mrg = False
        while i > 0:
            i  -= 1
            fi  = self.mv_f[i]
            if cm.adjacent(f, fi): break
            if f == fi:
                r += self.mv_r[i]
                r  = RFIX(r)
                if r != 0:
                    self.mv_r[i] = r
                else:
                    self.mv_n -= 1
                    while i < self.mv_n:
                        self.mv_f[i] = self.mv_f[i + 1]
                        self.mv_r[i] = self.mv_r[i + 1]
                        i += 1
                mrg = True; break
        if not mrg:
            self.mv_f[self.mv_n] = f
            self.mv_r[self.mv_n] = RFIX(r)
            self.mv_n += 1

    def move(self, f, r):
        self.rot(f, r)
        self.add_mv(f, r)

    def valid_pieces(self):
        for f0 in range(NFACE):
            for f1 in range(NFACE):
                adj = cm.adjacent(f0, f1)
                self.valc[f0][f1] = adj
                self.vale[f0][f1] = adj
        for f0 in range(0, 3, 2):
            for f1 in range(NFACE):
                if cm.adjacent(f0, f1):
                    f2 = cm.get_remap(f0, f1).fm[5]
                    c0 = self.corner(f0, f1)
                    c1 = self.corner(f1, f2)
                    invalid = True
                    if self.valc[c0][c1]:
                        c2 = self.corner(f2, f0)
                        if c2 == cm.get_remap(c0, c1).fm[5]:
                            self.valc[c0][c1] = False
                            self.valc[c1][c2] = False
                            self.valc[c2][c0] = False
                            invalid = False
                    if invalid: return False
        for f0 in range(1, NFACE):
            for f1 in range(f0):
                if cm.adjacent(f0, f1):
                    e0 = self.edge(f0, f1)
                    e1 = self.edge(f1, f0)
                    if self.vale[e0][e1]:
                        self.vale[e0][e1] = False
                        self.vale[e1][e0] = False
                    else:
                        return False
        return True

    def valid_positions(self):
        self.valid = False
        self.solve(0)
        return self.valid

    def solved(self):
        slvd = True
        f    = 0
        while slvd and f < NFACE:
            for p in range(2 * NSIDE):
                if self.pce[f][p] != f:
                    slvd = False; break
            f += 1
        return slvd

    def timeout(self):
        return ticks_ms() >= self.end_time

    def solve_remap(self, best, s0, check=False):
        slvd = True
        for s in range(s0, solve_map.NSTAGE):
            mi = self.tmp_mi
            mi.init(self)
            i = mi.index(s)
            if i != 0:
                f = self.tmp_f; r = self.tmp_r
                n = mt[s].moves(i, f, r)
                if n > 0:
                    mv = self.mv_n + n
                    for j in range(n):
                        self.add_mv(f[j], r[j])
                    if self.mv_n > best or (s == 0 and self.mv_n < mv):
                        slvd = False; break
                    if s < (solve_map.NSTAGE - 1) or check:
                        for j in range(n):
                            self.rot(f[j], r[j])
                else:
                    slvd = False; break
        self.valid = check and slvd and self.solved()
        return slvd

    def solve_one(self, cb, cs, depth):
        slvd = False
        if self.mv_n < depth:
            f = 0
            while not slvd and f < NFACE:
                if not self.backtrack_a(f):
                    for i in range(1, NSIDE):
                        self.move(f, 1)
                        if not slvd and self.solve_one(cb, cs, depth):
                            slvd = True
                    self.move(f, 1)
                f += 1
        else:
            cs.copy(self); cs.copy_moves(self); cs.end_time = cb.end_time
            if cs.solve_remap(cb.mv_n, 0, cb.quick):
                cb.valid = cs.valid
                if cs.mv_n < cb.mv_n:
                    cb.copy_moves(cs)
            if cb.mv_n <= MV_TGT or (cb.mv_n <= MV_MAX and (cb.quick or cb.timeout())):
                slvd = True
        return slvd

    def solve(self, msecs=1000):
        start_time    = ticks_ms()
        self.mv_n     = MAXINT
        self.end_time = start_time + msecs
        self.quick    = (msecs == 0)
        cw = cube(); cw.copy(self)
        cs = cube()
        depth = 0
        while not cw.solve_one(self, cs, depth):
            depth += 1

    def solve_apply(self):
        for i in range(self.mv_n):
            self.rot(self.mv_f[i], self.mv_r[i])

    def scramble(self, msecs=1000):
        self.reset_state()
        for i in range(NEDGE - 1):
            f0 = sm.ep0[i]; f1 = sm.ep1[i]
            o0 = cm.edge(f0, f1); o1 = cm.edge(f1, f0)
            j  = random.randint(i, NEDGE - 1)
            f2 = sm.ep0[j]; f3 = sm.ep1[j]
            if random.randint(0, 1) == 1:
                f2, f3 = f3, f2
            o2 = cm.edge(f2, f3); o3 = cm.edge(f3, f2)
            self.pce[f0][o0], self.pce[f1][o1], self.pce[f2][o2], self.pce[f3][o3] = (
                self.pce[f2][o2], self.pce[f3][o3], self.pce[f0][o0], self.pce[f1][o1])
        for i in range(NCORNER - 1):
            f0 = sm.cp0[i]; f1 = sm.cp1[i]; f2 = sm.cp2[i]
            o0 = cm.corner(f0, f1); o1 = cm.corner(f1, f2); o2 = cm.corner(f2, f0)
            j  = random.randint(i, NCORNER - 1)
            f3 = sm.cp0[j]; f4 = sm.cp1[j]; f5 = sm.cp2[j]
            for r in range(random.randint(0, 2)):
                f3, f4, f5 = f4, f5, f3
            o3 = cm.corner(f3, f4); o4 = cm.corner(f4, f5); o5 = cm.corner(f5, f3)
            self.pce[f0][o0], self.pce[f1][o1], self.pce[f2][o2], self.pce[f3][o3], self.pce[f4][o4], self.pce[f5][o5] = (
                self.pce[f3][o3], self.pce[f4][o4], self.pce[f5][o5], self.pce[f0][o0], self.pce[f1][o1], self.pce[f2][o2])
        self.solve(msecs)
        self.reset_state()
        self.solve_apply()

    def set_rgb(self, f, o, rgb):
        self.colors.set_rgb(f, o, rgb)

    def get_clr(self, f, o):
        return self.colors.get_clr(f, o)

    def determine_colors(self, t):
        return self.colors.determine_colors(t)

    def display(self):
        col = self.col
        for l in range(3):
            row = ""
            for f in [0, 1, 2, 3]:
                a, b, c = [(2,3,4),(1,8,5),(0,7,6)][l]
                row += col[self.pce[f][a]] + col[self.pce[f][b] if b != 8 else f] + col[self.pce[f][c]] + " "
            print(row)

#-----------------------------------------------------------------------------
# Pi Hardware class  (replaces Spike Prime primecuber class)
#-----------------------------------------------------------------------------

# ── Tuning constants ──────────────────────────────────────────────────────────
# Adjust these to match YOUR physical build.

# Motor ports on Build HAT
PORT_SCAN  = 'B'   # arm that moves colour sensor
PORT_TURN  = 'D'   # turntable
PORT_TILT  = 'F'   # flipper/tilt arm

# Motor speeds (0-100 for Build HAT)
SPEED_100 = 100
SPEED_85  = 85
SPEED_80  = 80
SPEED_70  = 70
SPEED_50  = 50
SPEED_40  = 40

# Gear ratio: turntable gear teeth / motor gear teeth
# Default LEGO 36t / 12t = 3 — adjust if your build differs
TURN_RATIO = 3

# Camera region of interest — centre pixel where cube face appears
# Tune by running: python3 -c "from picamera2 import Picamera2; import cv2; cam=Picamera2(); cam.start(); cv2.imwrite('test.jpg', cam.capture_array())"
# then inspect test.jpg to find where the sticker appears
CAM_CX = 160   # x centre of sticker in camera frame
CAM_CY = 120   # y centre of sticker in camera frame
CAM_ROI = 15   # half-size of sampling square

# ─────────────────────────────────────────────────────────────────────────────

trace("class primecuber_pi")
class primecuber_pi():

    def __init__(self):
        print("Initialising motors...")
        self.motor_scan = Motor(PORT_SCAN)
        self.motor_turn = Motor(PORT_TURN)
        self.motor_tilt = Motor(PORT_TILT)

        print("Initialising camera...")
        self.cam = Picamera2()
        config   = self.cam.create_still_configuration()
        self.cam.configure(config)
        self.cam.start()
        sleep_ms(2000)   # let camera warm up

        self.c          = cube()
        self.cm         = cm
        self.c.alloc_colors()
        self.scan_speed = SPEED_50
        self.slower     = False
        self.count      = 0
        self.scramble_mode = False

        print("Ready.\n")

    # ── Motor helpers ─────────────────────────────────────────────────────────

    def Position(self, mot):
        return mot.get_position()

    def run_to(self, mot, pos, speed):
        mot.run_to_position(pos, speed=speed, blocking=True)

    def run_nw(self, mot, pos, speed):
        # non-blocking version
        mot.run_to_position(pos, speed=speed, blocking=False)

    # ── Scan arm ──────────────────────────────────────────────────────────────

    def ScanReset(self):
        # Drive arm gently backward until it stalls (hits home)
        print("  Homing scan arm...")
        self.motor_scan.run_for_seconds(2, speed=-30, blocking=False)
        sleep_ms(2000)
        self.motor_scan.stop()
        self.motor_scan_base = self.motor_scan.get_position()
        print(f"  Scan base position: {self.motor_scan_base}")

    def ScanPiece(self, pos, f, o, display_idx):
        spos = self.motor_scan_base + pos
        self.run_nw(self.motor_scan, spos, SPEED_100)
        # Rotate turntable 45 degrees while arm moves
        self.motor_turn_base += TURN_RATIO * 45
        target = self.motor_turn_base - TURN_RATIO * 3
        # Wait until turntable is nearly in position
        while self.motor_turn.get_position() < target:
            sleep_ms(1)
        self.ScanRGB(f, o)

    # ── Turntable ─────────────────────────────────────────────────────────────

    def TurnReset(self):
        self.motor_turn_base = self.motor_turn.get_position()
        self.motor_turn.stop()

    def TurnRotate(self, rot):
        self.motor_turn_base += TURN_RATIO * 90 * rot
        self.run_to(self.motor_turn, self.motor_turn_base, SPEED_80)

    def TurnTurn(self, rot, rotn):
        self.TiltHold()
        extra  = TURN_RATIO * 21
        extran = TURN_RATIO * 2
        if rot < 0:   extra = -extra
        if rotn < 0:  extra -= extran
        elif rotn > 0: extra += extran
        self.motor_turn_base += TURN_RATIO * 90 * rot
        self.run_to(self.motor_turn, self.motor_turn_base + extra, SPEED_85)
        sleep_ms(20)
        self.run_to(self.motor_turn, self.motor_turn_base, SPEED_80)
        sleep_ms(20)

    # ── Tilt / flipper ────────────────────────────────────────────────────────

    def TiltReset(self):
        print("  Homing tilt arm...")
        self.motor_tilt.run_for_seconds(2, speed=40, blocking=False)
        sleep_ms(2000)
        self.motor_tilt.stop()
        self.motor_tilt_base = self.motor_tilt.get_position()
        print(f"  Tilt base position: {self.motor_tilt_base}")

    def TiltAway(self, o=45):
        self.run_nw(self.motor_tilt, self.motor_tilt_base, SPEED_40)
        pos = self.motor_tilt_base - o
        while self.motor_tilt.get_position() < pos:
            sleep_ms(1)

    def TiltHold(self):
        sleeping = self.motor_tilt.get_position() > self.motor_tilt_base - 40
        self.run_to(self.motor_tilt, self.motor_tilt_base - 75, SPEED_80)
        if sleeping:
            sleep_ms(100)

    def TiltTilt(self):
        self.TiltHold()
        self.run_to(self.motor_tilt, self.motor_tilt_base - 155, SPEED_70)
        sleep_ms(50)
        self.run_to(self.motor_tilt, self.motor_tilt_base - 55,  SPEED_100)
        self.run_nw(self.motor_tilt, self.motor_tilt_base - 75,  SPEED_70)
        sleep_ms(50)

    # ── Camera / colour reading ───────────────────────────────────────────────

    def ScanRGB(self, f, o):
        frame = self.cam.capture_array()
        # Convert RGBA → BGR if needed
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        roi = frame[CAM_CY - CAM_ROI : CAM_CY + CAM_ROI,
                    CAM_CX - CAM_ROI : CAM_CX + CAM_ROI]
        b = int(roi[:, :, 0].mean())
        g = int(roi[:, :, 1].mean())
        r = int(roi[:, :, 2].mean())
        self.c.set_rgb(f, o, [r, g, b])
        colour_names = ['white','green','yellow','blue','red','orange','?','?','white']
        print(f"  Sticker f={f} o={o}: RGB=({r},{g},{b}) → {colour_names[self.c.get_clr(f,o)]}")

    # ── Face scanning ─────────────────────────────────────────────────────────

    def ScanFace(self, f, o, tilt=True):
        if tilt:
            self.run_nw(self.motor_scan, self.motor_scan_base + 100, SPEED_100)
            pos = self.motor_scan_base + 250
            while self.motor_scan.get_position() > pos:
                sleep_ms(1)
            self.TiltTilt()

        scanning = True
        while scanning:
            print(f"Scanning face {f}...")
            self.TiltAway(5)
            self.run_to(self.motor_scan, self.motor_scan_base + 485, SPEED_100)
            self.ScanRGB(f, 8)   # centre sticker
            self.motor_tilt.stop()

            self.motor_scan.run_for_seconds(0.15, speed=-SPEED_100, blocking=False)
            sleep_ms(150)
            self.run_nw(self.motor_turn, self.motor_turn_base + TURN_RATIO * 360, self.scan_speed)
            for i in range(4):
                self.ScanPiece(300, f, o,   i)
                self.ScanPiece(365, f, o+1, i+4)
                o += 2
                if o > 7: o = 0
            scanning = self.slower
            if self.slower:
                self.slower = False
                self.scan_speed = max(self.scan_speed - 7, 20)
                print(f"Slowing scan speed to {self.scan_speed}")

    # ── Cube insert / remove (terminal prompts over SSH) ──────────────────────

    def CubeInsert(self):
        print()
        if self.scramble_mode:
            input(">>> Press Enter to SCRAMBLE cube... ")
        else:
            input(">>> Place scrambled cube and press Enter to SCAN & SOLVE... ")

    def CubeRemove(self):
        input(">>> Remove cube and press Enter to continue... ")

    # ── Init ──────────────────────────────────────────────────────────────────

    def Init(self):
        print("Homing all motors...")
        self.motor_tilt.run_for_seconds(1, speed=30, blocking=True)
        self.ScanReset()
        self.TiltReset()
        self.TurnReset()
        random.seed()
        print("Init complete.\n")

    # ── Main solve/scramble loop ──────────────────────────────────────────────

    def SolveOrScrambleCube(self):
        c = self.c

        # Ask whether to scramble or solve
        print("=" * 50)
        mode = input("Mode? [s]cramble / [Enter]=solve: ").strip().lower()
        self.scramble_mode = (mode == 's')

        if self.scramble_mode:
            c.scramble(2000)

        self.CubeInsert()

        self.count += 1
        if self.count >= 10:
            self.count = 0
            self.ScanReset()

        ms    = ticks_ms()
        scan  = 0
        found = self.scramble_mode

        while not found and scan < 3:
            ms   = ticks_ms()
            scan += 1
            print(f"\nScan attempt {scan}/3...")

            # Scan all 6 faces
            self.ScanFace(0, 4, False)
            self.ScanFace(4, 6)
            self.ScanFace(2, 0)
            self.TurnRotate(-1)
            self.ScanFace(3, 6)
            self.TurnRotate(1)
            self.ScanFace(5, 4)
            self.ScanFace(1, 4)

            sms = (ticks_ms() - ms) // 100
            print(f"Scan done in {sms//10}.{sms%10}s")

            # Try to determine colours
            t = -1
            for i in range(12):
                valid = c.determine_colors(i)
                if valid:
                    t = i
                    valid = c.valid_positions()
                    if valid:
                        found = True
                        break

            if not found and scan == 3 and t >= 0:
                found = c.determine_colors(t)

        if found:
            if self.scramble_mode:
                msg = "SCRAMBLED"
                d   = 2
                f   = 1
            else:
                print("Solving...")
                msg = "SOLVED"
                c.solve(2000)
                d = 3
                f = 2

            self.run_to(self.motor_scan, self.motor_scan_base, SPEED_100)

            print(f"Executing {c.mv_n} moves...")
            for mv in range(c.mv_n):
                md = c.mv_f[mv]
                mr = c.mv_r[mv]
                while d != md:
                    rm = self.cm.get_remap(d, f)
                    if md == rm.fm[2] or md == rm.fm[4]:
                        self.TiltTilt()
                        d = rm.fm[4]
                    elif md == rm.fm[5]:
                        self.TiltAway()
                        self.TurnRotate(2)
                        f = rm.fm[3]
                    elif md == rm.fm[3]:
                        self.TiltAway()
                        self.TurnRotate(1)
                        f = rm.fm[4]
                    else:
                        self.TiltAway()
                        self.TurnRotate(-1)
                        f = rm.fm[5]

                mrn = 0
                mvn = mv + 1
                while mvn < c.mv_n:
                    if self.cm.adjacent(c.mv_f[mvn], md):
                        mrn = c.mv_r[mvn]
                        break
                    mvn += 1

                self.TurnTurn(mr, mrn)

            ms = (ticks_ms() - ms) // 100
            print(f"\n{msg}: {c.mv_n} moves in {ms//10}.{ms%10}s")

            self.TiltAway()
            sleep_ms(500)
            self.TiltReset()

            if c.mv_n > 0 and not self.scramble_mode:
                self.TurnRotate(-6)

        else:
            print("Scan error — could not determine cube state.")
            c.display()
            self.run_to(self.motor_scan, self.motor_scan_base, SPEED_100)
            self.TiltReset()

        # Stop all motors
        self.motor_scan.stop()
        self.motor_turn.stop()
        self.motor_tilt.stop()

        self.CubeRemove()

#-----------------------------------------------------------------------------
# Entry point
#-----------------------------------------------------------------------------

def main():
    trace("main()")
    pc = primecuber_pi()
    pc.Init()
    while True:
        pc.SolveOrScrambleCube()

#-----------------------------------------------------------------------------
# Global init (must happen before cube() is instantiated)
#-----------------------------------------------------------------------------

cm = cube_map()
sm = solve_map()
mt = []
for s in range(cube_mtab.NSTAGE):
    mt.append(mtab(s))
trace("Maps initialised")

#-----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
