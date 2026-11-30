"""Convert the URW Nimbus Sans OTF (CFF) fonts, the Helvetica clone that the TikZ figures use via helvet, to TrueType
so that matplotlib embeds them as Type 42 (pdf.fonttype=42). Based on the fontTools otf2ttf example (cu2qu)."""
import sys
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
def conv(src, dst, max_err=1.0):
    f = TTFont(src); gs = f.getGlyphSet(); glyf = {}
    for name in f.getGlyphOrder():
        pen = TTGlyphPen(gs); gs[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True)); glyf[name] = pen.glyph()
    f['loca'] = newTable('loca'); f['glyf'] = t = newTable('glyf'); t.glyphOrder = f.getGlyphOrder(); t.glyphs = glyf
    del f['CFF ']
    if 'VORG' in f: del f['VORG']
    f['maxp'] = m = newTable('maxp'); m.tableVersion = 0x00010000
    for k in ('maxZones', 'maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs', 'maxStackElements', 'maxSizeOfInstructions', 'maxComponentElements'): setattr(m, k, 0)
    m.maxZones = 1; f['head'].glyphDataFormat = 0; f['head'].indexToLocFormat = 0
    f['post'].formatType = 2.0; f['post'].extraNames = []; f['post'].mapping = {}; f['post'].glyphOrder = None
    for rec in f['name'].names:                      # own family name, so matplotlib never picks the CFF original
        if rec.nameID in (1, 16): rec.string = 'Nimbus Sans TT'
        elif rec.nameID in (3, 4): rec.string = str(rec.toUnicode()).replace('Nimbus Sans', 'Nimbus Sans TT')
        elif rec.nameID == 6: rec.string = str(rec.toUnicode()).replace('NimbusSans', 'NimbusSansTT')
    f.sfntVersion = '\x00\x01\x00\x00'; f.save(dst)
for w in ('Regular', 'Bold'):
    conv(f'/usr/share/fonts/opentype/urw-base35/NimbusSans-{w}.otf', f'{sys.argv[1]}/NimbusSans-{w}.ttf')
