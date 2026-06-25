from pathlib import Path
from configparser import ConfigParser
import shutil
import pandas as pd
import yaml

MOT_TRAIN = Path('/kaggle/working/MOT20/train')
YOLO_OUT  = Path('/kaggle/working/Data/mot20_yolo')

SPLITS = {
    'train': ['MOT20-01', 'MOT20-03', 'MOT20-05'],
    'val'  : ['MOT20-02'],
}

FRAME_STEP     = 2
MIN_VISIBILITY = 0.1
PEDESTRIAN_CLS = 1
ANNOTATED_CONF = 1


def read_seq_info(seq_dir):
    cfg = ConfigParser()
    cfg.read(seq_dir / 'seqinfo.ini')
    return int(cfg['Sequence']['imWidth']), int(cfg['Sequence']['imHeight'])


def convert_sequence(seq_dir, img_out, lbl_out):
    seq_name     = seq_dir.name
    img_w, img_h = read_seq_info(seq_dir)

    df = pd.read_csv(
        seq_dir / 'gt' / 'gt.txt',
        header=None,
        names=['fr','id','x','y','w','h','conf','cls','vis'],
        dtype={'fr':int,'id':int,'x':float,'y':float,'w':float,
               'h':float,'conf':int,'cls':int,'vis':float},
    )
    df = df[
        (df['conf'] == ANNOTATED_CONF) &
        (df['cls']  == PEDESTRIAN_CLS) &
        (df['vis']  >= MIN_VISIBILITY)
    ].copy()
    df = df[df['fr'] % FRAME_STEP == 0]

    df['cx'] = (df['x'] + df['w'] / 2) / img_w
    df['cy'] = (df['y'] + df['h'] / 2) / img_h
    df['nw'] =  df['w'] / img_w
    df['nh'] =  df['h'] / img_h
    for col in ['cx','cy','nw','nh']:
        df[col] = df[col].clip(0.0, 1.0)

    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for fr_num, group in df.groupby('fr'):
        fr_int = int(fr_num)
        stem   = f'{seq_name}_{fr_int:06d}'
        src = seq_dir / 'img1' / f'{fr_int:06d}.jpg'
        dst = img_out / f'{stem}.jpg'
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except (OSError, NotImplementedError):
                shutil.copy2(src, dst)
        lines = [
            f'0 {r.cx:.6f} {r.cy:.6f} {r.nw:.6f} {r.nh:.6f}'
            for r in group[['cx','cy','nw','nh']].itertuples(index=False)
        ]
        (lbl_out / f'{stem}.txt').write_text('\n'.join(lines))

    print(f'  {seq_name}: {df["fr"].nunique()} frames, '
          f'{len(df)} boxes  ({img_w}x{img_h})')


def write_data_yaml():
    cfg = {
        'path'  : str(YOLO_OUT),
        'train' : 'images/train',
        'val'   : 'images/val',
        'nc'    : 1,
        'names' : ['person'],
    }
    (YOLO_OUT / 'data.yaml').write_text(
        yaml.dump(cfg, default_flow_style=False)
    )
    print('data.yaml written.')


def main():
    print(f'MOT_TRAIN : {MOT_TRAIN}')
    print(f'YOLO_OUT  : {YOLO_OUT}\n')

    for split, seq_names in SPLITS.items():
        print(f'[{split}]')
        for seq_name in seq_names:
            seq_dir = MOT_TRAIN / seq_name
            if not (seq_dir / 'gt' / 'gt.txt').exists():
                print(f'  {seq_name}: no gt.txt — skipping')
                continue
            convert_sequence(
                seq_dir = seq_dir,
                img_out = YOLO_OUT / 'images' / split,
                lbl_out = YOLO_OUT / 'labels' / split,
            )
        print()

    write_data_yaml()
    print('Conversion complete.')


if __name__ == '__main__':
    main()