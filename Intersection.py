#!usr/bin/env python
# -*- coding: utf-8 -*- 
# 
def calcBoxBoxIntersection(box1,box2):
    b1x1 = box1[0]
    b1y1 = box1[1]
    b1x2 = box1[2]
    b1y2 = box1[3]

    b2x1 = box2[0]
    b2y1 = box2[1]
    b2x2 = box2[2]
    b2y2 = box2[3]

    if b1y1 > b1y2:
        b1y1, b1y2 = b1y2, b1y1

    if b1x1 > b1x2:
        b1x1, b1x2 = b1x2, b1x1

    if b2y1 > b2y2:
        b2y1, b2y2 = b2y2, b2y1

    if b2x1 > b2x2:
        b2x1, b2x2 = b2x2, b2x1

    if b2x2 < b1x1 or b2x1 > b1x2 or b2y2 < b1y1 or b2y1 > b1y2:
        return None

    x1 = b1x1
    if b2x1 > x1:
        x1 = b2x1

    x2 = b1x2
    if b2x2 < x2:
        x2 = b2x2

    y1 = b1y1
    if b2y1 > y1:
        y1 = b2y1

    y2 = b1y2
    if b2y2 < y2:
        y2 = b2y2

    return [ x1, y1, x2, y2 ]

def calcPntBoxIntersection(pos,box):
    bx1 = box[0]
    by1 = box[1]
    bx2 = box[2]
    by2 = box[3]

    if by1 > by2:
        by1, by2 = by2, by1

    if bx1 > bx2:
        bx1, bx2 = bx2, bx1

    px = pos[0]
    py = pos[1]
    if px < bx1 or px > bx2:
        return False
    if py < by1 or py > by2:
        return False
    return True

