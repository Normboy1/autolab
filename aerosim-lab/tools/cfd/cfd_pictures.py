"""Pressure pictures from airframe_cfd.py runs.

    .venv-design/bin/python tools/cfd/cfd_pictures.py heron a4 OUT.png "caption"
"""
import json
import sys
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

ROOT = Path(__file__).resolve().parents[3] / "runs" / "airframe_cfd"
name, case, out, caption = sys.argv[1:5]
res = json.loads((ROOT / name / "results.json").read_text())
V = res["ref"]["V"]
rd = vtk.vtkXMLPolyDataReader()
rd.SetFileName(str(sorted((ROOT / name / case).glob("postProcessing/surf/*/body.vtp"))[-1]))
rd.Update()
pd = rd.GetOutput()
data = pd.GetCellData() if pd.GetCellData().HasArray("p") else pd.GetPointData()
cp = numpy_to_vtk(vtk_to_numpy(data.GetArray("p")) / (0.5 * V * V), deep=True)
cp.SetName("Cp")
data.AddArray(cp)
data.SetActiveScalars("Cp")
src = [pd]
if res["half_model"]:
    f = vtk.vtkReflectionFilter()
    f.SetInputData(pd); f.SetPlaneToYMin(); f.CopyInputOff(); f.Update()
    g = vtk.vtkGeometryFilter(); g.SetInputData(f.GetOutput()); g.Update()
    src.append(g.GetOutput())
lut = vtk.vtkColorTransferFunction()
for x, c in ((-1.2, (.10, .20, .55)), (-.5, (.35, .60, .85)), (0, (.95, .95, .93)), (.5, (.95, .60, .35)), (1, (.65, .08, .12))):
    lut.AddRGBPoint(x, *c)
win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetSize(1500, 1000); win.SetMultiSamples(8)
u = np.array(res["cases"][case]["direction"], float)
side = u[1] != 0
views = [("from above, ahead", (-1, -.8, .8) if not side else (-.8, -1, .8)), ("from below, ahead", (-1, -.8, -.7) if not side else (-.8, -1, -.7))]
for i, (label, d) in enumerate(views):
    r = vtk.vtkRenderer(); r.SetViewport(i / 2, 0, (i + 1) / 2, 1); r.SetBackground(.16, .18, .21); win.AddRenderer(r)
    for s in src:
        m = vtk.vtkPolyDataMapper(); m.SetInputData(s); m.SetLookupTable(lut); m.SetScalarRange(-1.2, 1)
        m.SetScalarMode(3 if data is pd.GetPointData() else 4); m.SelectColorArray("Cp"); m.UseLookupTableScalarRangeOff()
        a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetAmbient(.45); a.GetProperty().SetDiffuse(.6); r.AddActor(a)
    b = np.array(r.ComputeVisiblePropBounds()).reshape(3, 2); c = b.mean(1); L = np.ptp(b, 1).max()
    d = np.array(d, float) / np.linalg.norm(d)
    cam = r.GetActiveCamera(); cam.SetFocalPoint(*c); cam.SetPosition(*(c + 5 * L * d)); cam.SetViewUp(0, 0, 1); cam.ParallelProjectionOn()
    r.ResetCamera(); cam.Zoom(1.0); r.ResetCameraClippingRange()

    def text(s, x, y, size):
        t = vtk.vtkTextActor(); t.SetInput(s); t.GetTextProperty().SetFontSize(size); t.GetTextProperty().SetColor(.95, .95, .95)
        t.SetPosition(x, y); r.AddViewProp(t)
    text(label, 20, 20, 20)
    if i == 0:
        text(caption, 20, 945, 24)
    else:
        bar = vtk.vtkScalarBarActor(); bar.SetLookupTable(lut); bar.SetTitle("pressure coefficient"); bar.SetNumberOfLabels(5)
        bar.SetOrientationToHorizontal(); bar.SetPosition(.3, .02); bar.SetWidth(.65); bar.SetHeight(.09); bar.SetLabelFormat("{:.1f}")
        r.AddViewProp(bar)
win.Render()
w = vtk.vtkWindowToImageFilter(); w.SetInput(win); w.ReadFrontBufferOff(); w.Update()
p = vtk.vtkPNGWriter(); p.SetFileName(out); p.SetInputConnection(w.GetOutputPort()); p.Write()
