"""Summarize final-mesh checks as the batch publishes each finished clip."""
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import median


class MeshReport:
    def __init__(self, folder, destination):
        self.folder=folder
        self.destination=destination
        self.rows={}

    def write(self):
        changed=False
        for file in self.folder.glob("*.qa.json.gz"):
            stat=file.stat()
            key=int(file.name.split(".")[0])
            if key in self.rows and self.rows[key][0]==stat.st_mtime_ns:
                continue
            with gzip.open(file,"rt",encoding="utf8") as stream:
                data=json.load(stream)
            frames=data["frames"]
            wrists=[v for row in frames for v in row[:2] if v is not None]
            shapes=[v for row in frames for v in row[4:6] if v is not None]
            self.rows[key]=(stat.st_mtime_ns,{
                "motion":Path(data["motion"]).stem,"rendered_frames":len(frames),
                "median_wrist_proxy_error_shoulder_widths":round(median(wrists),4) if wrists else "",
                "median_fingertip_shape_error":round(median(shapes),4) if shapes else "",
                "clearance_over_5mm_frames":" ".join(str(i+1) for i,r in enumerate(frames) if r[2]>5),
                "same_hand_crossing_frames":" ".join(str(i+1) for i,r in enumerate(frames) if r[3]),
            })
            changed=True
        if self.rows and (changed or not self.destination.exists()):
            staging=self.destination.with_suffix(".tmp")
            with staging.open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.DictWriter(f,fieldnames=list(next(iter(self.rows.values()))[1]))
                writer.writeheader()
                writer.writerows(self.rows[k][1] for k in sorted(self.rows))
            try:
                os.replace(staging,self.destination)
            except PermissionError:
                staging.unlink(missing_ok=True)
                self.rows.clear()  # Retry after a spreadsheet viewer releases the file.
