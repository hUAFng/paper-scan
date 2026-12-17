"""Run from repo root with python -m experiments.fusion.m81_web_validation.measure."""
import csv
import time
from pathlib import Path

import cv2
import psutil

from experiments.fusion.m8_web.examples import examples
from experiments.fusion.m8_web.web_backend import run_task

if __name__ == "__main__":
    cv2.setNumThreads(1)
    with Path(__file__).with_name("performance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode","frames","order","size","ocr","status","wall_s","process_peak_MiB"])
        for mode,n,order,size,ocr in [
            ("legacy",1,"BA",0,False), ("dewarp",1,"BA",0,False),
            ("dewarp",1,"BA",0,False), ("dewarp",1,"BA",2000,False),
            ("fusion",5,"BA",0,False), ("fusion",8,"BA",0,False),
            ("joint",5,"BA",0,False), ("joint",5,"AB",0,False),
            ("joint",5,"BA",0,True), ("fusion",9,"BA",0,False)
        ]:
            frames = examples(mode,n)
            start = time.perf_counter()
            result = run_task(frames,mode=mode,order=order,width=size,height=size,
                              dewarp="traditional" if mode=="legacy" else "model",
                              ocr="识别原色结果" if ocr else "不执行")
            row = [mode,n,order,size,bool(result.get("ocr_text")),result["status"],
                   round(time.perf_counter()-start,3),round(psutil.Process().memory_info().peak_wset/2**20,1)]
            print(row, result.get("diagnostics",{}).get("ocr"),flush=True)
            writer.writerow(row)
            stream.flush()
            del result
