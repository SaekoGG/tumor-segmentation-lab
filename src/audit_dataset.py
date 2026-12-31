"""Audit COCO annotations and exact duplicates across dataset splits."""
import argparse
import hashlib
import json
from pathlib import Path

EXT={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}

def rectangular(seg, bbox, tolerance=0.01):
    """Check whether a polygon approximately covers its rectangular bounding box."""
    if not isinstance(seg,list) or len(seg)!=1 or len(seg[0])<8 or len(seg[0])%2 or len(bbox)!=4:
        return False
    points=list(zip(seg[0][::2],seg[0][1::2]))
    x,y,w,h=bbox
    if w<=0 or h<=0:
        return False
    eps=max(1e-4,tolerance*max(w,h))
    if any(not (x-eps<=px<=x+w+eps and y-eps<=py<=y+h+eps) for px,py in points):
        return False
    area=abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points,points[1:]+points[:1])))/2
    return abs(area-w*h)/(w*h)<=tolerance

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True,help="Directory containing train, valid, and test")
    p.add_argument("--out",type=Path,default=Path("dataset_audit.json"))
    a=p.parse_args()
    reports={}
    hashes={}
    for split in ("train","valid","test"):
        folder=a.dataset/split
        coco=json.loads((folder/"_annotations.coco.json").read_text(encoding="utf-8-sig"))
        annotations=coco["annotations"]
        annotated={ann["image_id"] for ann in annotations}
        info={"images":len(coco["images"]),"annotations":len(annotations),"rectangular_bbox_like":sum(rectangular(ann.get("segmentation"),ann.get("bbox",[])) for ann in annotations),
              "rle":sum(isinstance(ann.get("segmentation"),dict) for ann in annotations),
              "images_without_annotations":sum(im["id"] not in annotated for im in coco["images"]),"missing_images":[]}
        for im in coco["images"]:
            path=folder/im["file_name"]
            if not path.is_file():
                info["missing_images"].append(im["file_name"])
                continue
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            hashes.setdefault(h,[]).append((split,im["file_name"]))
        reports[split]=info
        print(f"{split}: {info['images']} images, {info['annotations']} annotations, {info['rectangular_bbox_like']} bounding-box-like, {info['rle']} RLE, {len(info['missing_images'])} missing images.")
    duplicates=[files for files in hashes.values() if len({s for s,_ in files})>1]
    result={"splits":reports,"exact_cross_split_duplicate_groups":duplicates,
            "notes":"Approximate rectangularity based on area and bounding box; exact duplicate checking does not establish patient independence."}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Exact duplicate groups across splits : {len(duplicates)}")
    print("Patient independence: not verified because patient identifiers are unavailable.")
    print(a.out)
if __name__=="__main__":
    main()
