"""Local side-by-side player. Video preparation runs outside the UI process."""
import logging
from pathlib import Path
from time import perf_counter, time
import tkinter as tk
from tkinter import ttk

import imageio_ffmpeg
logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)
from PIL import Image, ImageTk

from clip_library import database, initialize, library_path, start_batch


# Zero-based, end-exclusive intervals from the burned-in caption changes.
import json
SIGN_RANGES=json.loads(Path(__file__).with_name("caption-ranges.json").read_text(encoding="utf8"))

class Picker:
    def __init__(self, root):
        self.root=root
        self.folder=library_path()
        initialize(self.folder)
        self.catalog=database(self.folder)
        self.entries=[]
        self.parts={}
        for key,name in self.catalog.execute("select id,name from clips order by id"):
            stem=Path(name).stem
            group=stem.split("_hamer_motion")[0]
            if group in SIGN_RANGES:
                for start,end,label in SIGN_RANGES[group]:
                    part=-(len(self.parts)+1)
                    self.parts[part]=(key,start,end)
                    self.entries.append((part,f"{label} — {group}"))
            else:
                self.entries.append((key,name))
        self.selected=None
        self.decoder=None
        self.job=None
        self.monitor=None
        self.playing=False
        self.displayed=-1
        self.ready=set()
        self.batch=None
        root.title("SMPL-X sign tester")
        sidebar=ttk.Frame(root,padding=8)
        sidebar.pack(side="left",fill="y")
        ttk.Label(sidebar,text="Search by Amharic sign or clip ID").pack(anchor="w")
        self.search=tk.StringVar()
        ttk.Entry(sidebar,textvariable=self.search).pack(fill="x")
        self.only_ready=tk.BooleanVar()
        ttk.Checkbutton(sidebar,text="Ready clips only",variable=self.only_ready,command=self.filter).pack(anchor="w")
        self.listbox=tk.Listbox(sidebar,width=30,exportselection=False)
        self.listbox.pack(fill="both",expand=True)
        self.listbox.bind("<<ListboxSelect>>",self.select)
        self.library_label=ttk.Label(sidebar)
        self.library_label.pack(anchor="w")
        pane=ttk.Frame(root,padding=8)
        pane.pack(side="right")
        width=min(640,max(160,(root.winfo_screenwidth()-310)//2))
        width=min(width,max(160,int((root.winfo_screenheight()-165)*640/550)))
        height=round(550*width/640)
        self.size=(2*width,height)
        for col,title in enumerate(("Original clip","SMPL-X animation")):
            ttk.Label(pane,text=title).grid(row=0,column=col,sticky="w")
        self.canvas=tk.Canvas(pane,width=2*width,height=height,bg="#14212e",highlightthickness=0)
        self.canvas.grid(row=1,column=0,columnspan=2)
        pane.columnconfigure((0,1),weight=1,uniform="views")
        self.picture=self.canvas.create_image(0,0,anchor="nw")
        self.status=ttk.Label(pane)
        self.status.grid(row=2,column=0,columnspan=2,sticky="w")
        controls=ttk.Frame(pane)
        controls.grid(row=3,column=0,columnspan=2)
        ttk.Button(controls,text="Previous",command=lambda:self.step(-1)).pack(side="left")
        self.play=ttk.Button(controls,text="Play",command=self.toggle)
        self.play.pack(side="left")
        ttk.Button(controls,text="Next",command=lambda:self.step(1)).pack(side="left")
        self.search.trace_add("write",lambda *_:self.filter())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh()
        self.filter()
        if len(self.ready)<len(self.entries):
            self.batch=start_batch(self.folder)

    def refresh(self):
        counts=dict(self.catalog.execute("select state,count(*) from clips group by state"))
        old=self.ready
        self.ready={row[0] for row in self.catalog.execute("select id from clips where state='ready'")}
        for part,(parent,_,_) in self.parts.items():
            if parent in self.ready:self.ready.add(part)
        self.ready.difference_update(parent for parent,_,_ in self.parts.values())
        progress=f"{len(self.ready):,} / {len(self.entries):,} clips ready"
        if counts.get("failed"):
            progress+=f"   ·   {counts['failed']} failed"
        self.library_label.config(text=progress)
        if self.only_ready.get() and self.ready!=old:
            self.filter()
        if self.selected is not None and self.decoder is None and self.displayed<0:
            self.open_selection()
        self.monitor=self.root.after(1200,self.refresh)

    def stop_playback(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None
        if self.decoder is not None:
            self.decoder.close()
            self.decoder=None
        self.playing=False
        self.displayed=-1
        self.photo=None
        self.canvas.itemconfigure(self.picture,image="")
        self.play.config(text="Play")
        self.play.state(["disabled"])

    def filter(self):
        term=self.search.get().strip().casefold()
        self.matches=[(key,name) for key,name in self.entries if term in Path(name).stem.casefold()
                      and (not self.only_ready.get() or key in self.ready)]
        self.listbox.delete(0,"end")
        for _,name in self.matches:
            self.listbox.insert("end",Path(name).stem.replace("_hamer_motion",""))
        if self.matches:
            self.choose(next((i for i,entry in enumerate(self.matches) if entry[0]==self.selected),0))
        else:
            self.stop_playback()
            self.selected=None
            self.status.config(text="No matching clips")

    def choose(self,index):
        self.listbox.selection_clear(0,"end")
        self.listbox.selection_set(index)
        self.listbox.see(index)
        self.select()

    def step(self,offset):
        if self.matches:
            self.choose((self.index+offset)%len(self.matches))

    def select(self,event=None):
        selection=self.listbox.curselection()
        if not selection:return
        self.index=selection[0]
        key,_=self.matches[self.index]
        if key==self.selected:return
        self.stop_playback()
        self.selected=key
        self.parent,self.start,self.end=self.parts.get(key,(key,0,None))
        with self.catalog:
            self.catalog.execute("update clips set priority=? where id=? and state='queued'",(time(),self.parent))
        self.open_selection()

    def open_selection(self):
        state,total,fps,error=self.catalog.execute(
            "select state,frames,fps,error from clips where id=?",(self.parent,)).fetchone()
        if state=="failed":
            self.status.config(text=f"Could not prepare this clip: {error}")
        elif state!="ready":
            self.status.config(text="Rendering this clip in the background…" if state=="running"
                               else "Queued to render next. Ready clips can play now.")
        else:
            path=self.folder/f"{self.parent}.mp4"
            if not path.is_file():
                with self.catalog:
                    self.catalog.execute("update clips set state='queued',tries=0,priority=? where id=?",
                                         (time(),self.parent))
                self.batch=start_batch(self.folder)
                return
            self.total=(self.end or total)-self.start
            self.period=1/fps
            self.play.state(["!disabled"])
            self.toggle()

    def open_decoder(self):
        path=self.folder/f"{self.parent}.mp4"
        self.decoder=imageio_ffmpeg.read_frames(str(path),input_params=["-threads","1"]+([] if self.end else ["-stream_loop","-1"]),output_params=[
            "-filter_threads","1","-threads","1",
            "-vf",(f"trim=start_frame={self.start}:end_frame={self.end},setpts=PTS-STARTPTS," if self.end else "")+f"scale={self.size[0]}:{self.size[1]}","-fps_mode","passthrough"])
        next(self.decoder)

    def tick(self):
        self.job=None
        try:
            if self.decoder is None:
                self.open_decoder()
            try:
                frame=next(self.decoder)
            except StopIteration:
                self.decoder.close()
                self.open_decoder()
                frame=next(self.decoder)
                self.displayed=-1
            self.displayed=(self.displayed+1)%self.total
            self.photo=ImageTk.PhotoImage(Image.frombytes("RGB",self.size,frame))
            self.canvas.itemconfigure(self.picture,image=self.photo)
            self.status.config(text=f"Frame {self.displayed+1} / {self.total}")
            self.deadline=max(self.deadline+self.period,perf_counter()-self.period)
            self.job=self.root.after(max(1,round(1000*(self.deadline-perf_counter()))),self.tick)
        except (OSError,RuntimeError,StopIteration,ValueError) as exc:
            self.stop_playback()
            self.displayed=0
            self.status.config(text=f"Could not play the cached clip: {exc}")

    def toggle(self):
        self.playing=not self.playing
        self.play.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self.deadline=perf_counter()
            self.tick()
        elif self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None

    def close(self):
        if self.monitor is not None:
            self.root.after_cancel(self.monitor)
        self.stop_playback()
        self.catalog.close()
        self.root.destroy()


if __name__=="__main__":
    root=tk.Tk()
    app=Picker(root)
    root.mainloop()
