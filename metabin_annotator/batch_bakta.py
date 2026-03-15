import os
import subprocess
import argparse

# 默认 bakta 数据库路径
BAKTA_DB = '/root/autodl-tmp/metagenome-bin-annotator/bakta_db/db-light'


def run_bakta(bin_path, out_dir, threads=4, extra_args=None):
    """运行 bakta 分析单个 bin 文件"""
    bin_name = os.path.basename(bin_path)
    output_path = os.path.join(out_dir, bin_name + '_bakta')
    os.makedirs(output_path, exist_ok=True)
    cmd = [
        'bakta',
        '--db', BAKTA_DB,
        '--threads', str(threads),
        '--output', output_path,
        '--force',
        bin_path
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def batch_bakta(bin_folder, out_dir, threads=4, extra_args=None):
    """批量分析 bin 文件夹下所有 fasta 文件"""
    os.makedirs(out_dir, exist_ok=True)
    for fname in os.listdir(bin_folder):
        if fname.endswith('.fa') or fname.endswith('.fasta') or fname.endswith('.faa'):
            bin_path = os.path.join(bin_folder, fname)
            run_bakta(bin_path, out_dir, threads, extra_args)


def main():
    parser = argparse.ArgumentParser(description='批量对 bins 进行 bakta 注释分析')
    parser.add_argument('--bin_folder', required=True, help='bin 文件夹路径')
    parser.add_argument('--out_dir', required=True, help='bakta 输出文件夹')
    parser.add_argument('--threads', type=int, default=4, help='线程数')
    parser.add_argument('--extra_args', nargs=argparse.REMAINDER, help='bakta 额外参数')
    args = parser.parse_args()
    batch_bakta(args.bin_folder, args.out_dir, args.threads, args.extra_args)


if __name__ == '__main__':
    main()
