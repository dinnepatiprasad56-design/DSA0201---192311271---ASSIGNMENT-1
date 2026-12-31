import cv2, os, csv, numpy as np
from ultralytics import YOLO
os.makedirs('output', exist_ok=True)
model = YOLO('yolo11n.pt')
VEH = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
clahe = cv2.createCLAHE(2.0, (8, 8))

def preprocess(f):
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    return i / ((a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - i + 1e-9)

def run(condition, save=False):
    cap = cv2.VideoCapture('input/traffic.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS); W, H = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter('output/tracked.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H)) if save else None
    tracks, done, nid, n, dets = {}, {}, 1, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if condition == 'low_light': frame = cv2.convertScaleAbs(frame, alpha=0.35)
        if condition == 'occlusion': cv2.rectangle(frame, (300, 0), (360, H), (60, 60, 60), -1)
        img = preprocess(frame)
        r = model(img, verbose=False, conf=0.35, classes=list(VEH), agnostic_nms=True)[0]
        boxes = [(b.tolist(), int(c)) for b, c in zip(r.boxes.xyxy, r.boxes.cls)]
        dets += len(boxes)
        # tracking: greedy IoU matching; a lost track is kept for 15 frames
        pairs = sorted(((iou(t['box'], b), i, j) for i, t in tracks.items() for j, (b, _) in enumerate(boxes)), reverse=True)
        used_t, used_d = set(), set()
        for s, i, j in pairs:
            if s < 0.25 or i in used_t or j in used_d: continue
            used_t.add(i); used_d.add(j)
            tracks[i].update(box=boxes[j][0], miss=0); tracks[i]['cls'].append(boxes[j][1])
        for i in list(tracks):
            if i not in used_t: tracks[i]['miss'] += 1
            if tracks[i]['miss'] > 15: done[i] = tracks.pop(i)
        for j, (b, c) in enumerate(boxes):
            if j not in used_d:
                tracks[nid] = dict(box=b, cls=[c], miss=0, path=[], frames=[]); nid += 1
        for i, t in tracks.items():
            if t['miss']: continue
            x1, y1, x2, y2 = map(int, t['box'])
            t['path'].append(((x1+x2)//2, y2)); t['frames'].append(n)
            if save:
                lab = VEH[max(set(t['cls']), key=t['cls'].count)]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f'ID{i} {lab}', (x1, max(12, y1-4)), 0, 0.45, (0, 255, 255), 1)
                cv2.polylines(img, [np.int32(t['path'][-40:])], False, (0, 0, 255), 2)
        if save:
            out.write(img)
            if n % 120 == 60: cv2.imwrite(f'output/frame_{n:04d}.jpg', img)
        n += 1
    done.update(tracks)
    if out: out.release()
    return fps, n, dets, done

for cond in ['normal', 'low_light', 'occlusion']:
    fps, n, dets, done = run(cond, save=(cond == 'normal'))
    good = {i: t for i, t in done.items() if len(t['frames']) >= 10}
    print(f'{cond:10s} frames {n} detections {dets} stable tracks {len(good)}')
    if cond == 'normal':
        with open('output/traffic_analysis.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'class', 'direction', 'speed_px_per_s', 'seconds_visible'])
            count = {}
            for i, t in sorted(good.items()):
                p = np.array(t['path'], float); d = p[-1] - p[0]
                secs = (t['frames'][-1] - t['frames'][0]) / fps
                move = np.linalg.norm(d)
                direc = 'stationary' if move < 20 or move / secs < 10 else ('towards camera' if d[1] > 0 else 'away from camera')
                cls = VEH[max(set(t['cls']), key=t['cls'].count)]
                w.writerow([i, cls, direc, round(move / secs, 1), round(secs, 1)])
                if direc != 'stationary':
                    count[cls] = count.get(cls, 0) + 1
                    print(f'  ID{i} {cls}: {direc}, {move/secs:.0f} px/s over {secs:.1f} s')
        print('moving vehicle tracks by class:', count)
