import csv
from pathlib import Path
import argparse
import datetime
from jinja2 import Environment, FileSystemLoader, select_autoescape


TEMPLATE = '''
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>预处理报告</title>
    <style>
      body { font-family: Arial, sans-serif; padding: 20px }
      table { border-collapse: collapse; width: 100% }
      th, td { border: 1px solid #ccc; padding: 6px }
      .summary { margin-bottom: 12px }
      .images { display:flex; gap:10px; flex-wrap:wrap }
      .images img { max-width: 240px; border:1px solid #ddd }
    </style>
  </head>
  <body>
    <h1>预处理质量筛选报告</h1>
    <p>生成时间：{{ now }}</p>

    <div class="summary">
      <p><strong>输入目录：</strong> {{ directory }}</p>
      <p><strong>保留数量：</strong> {{ keep_count }} &nbsp; <strong>丢弃数量：</strong> {{ discard_count }}</p>
    </div>

    <h2>保留（Whitelist）示例</h2>
    <div class="images">
    {% for img in keep_samples %}
      <div><img src="{{ img }}" alt="keep"></div>
    {% endfor %}
    </div>

    <h2>丢弃（Blacklist）示例</h2>
    <div class="images">
    {% for img in discard_samples %}
      <div><img src="{{ img }}" alt="discard"></div>
    {% endfor %}
    </div>

    <h2>Whitelist（前 200 条）</h2>
    <table>
      <tr><th>文件名</th><th>组织占比</th></tr>
    {% for r in whitelist %}
      <tr><td>{{ r[0] }}</td><td>{{ r[1] }}</td></tr>
    {% endfor %}
    </table>

    <h2>Blacklist（前 200 条）</h2>
    <table>
      <tr><th>文件名</th><th>组织占比/错误</th></tr>
    {% for r in blacklist %}
      <tr><td>{{ r[0] }}</td><td>{{ r[1] }}</td></tr>
    {% endfor %}
    </table>

  </body>
</html>
'''


def read_csv(path, max_rows=None):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            rows.append(row)
    return rows


def build_report(directory, whitelist, blacklist, keep_dir=None, discard_dir=None, out_html='report.html'):
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    keep_samples = []
    discard_samples = []

    if keep_dir:
        p = Path(keep_dir)
        if p.exists():
            keep_samples = [str(x.as_posix()) for x in list(p.glob('*'))[:6]]

    if discard_dir:
        p = Path(discard_dir)
        if p.exists():
            discard_samples = [str(x.as_posix()) for x in list(p.glob('*'))[:6]]

    env = Environment(loader=FileSystemLoader('.'), autoescape=select_autoescape(['html']))
    template = env.from_string(TEMPLATE)

    html = template.render(
        now=now,
        directory=directory,
        keep_count=len(whitelist),
        discard_count=len(blacklist),
        keep_samples=keep_samples,
        discard_samples=discard_samples,
        whitelist=whitelist[:200],
        blacklist=blacklist[:200],
    )

    out = Path(directory) / out_html
    out.write_text(html, encoding='utf-8')
    return out


def main():
    p = argparse.ArgumentParser(description='Generate HTML report from whitelist/blacklist')
    p.add_argument('directory', help='patch directory containing whitelist/blacklist and kept/discarded')
    p.add_argument('--whitelist', default='whitelist.csv')
    p.add_argument('--blacklist', default='blacklist.csv')
    p.add_argument('--keep-dir', default='kept')
    p.add_argument('--discard-dir', default='discarded')
    p.add_argument('--out', default='report.html')
    args = p.parse_args()

    wl = read_csv(Path(args.directory) / args.whitelist)
    bl = read_csv(Path(args.directory) / args.blacklist)

    out = build_report(args.directory, wl, bl, keep_dir=Path(args.directory) / args.keep_dir, discard_dir=Path(args.directory) / args.discard_dir, out_html=args.out)
    print('报告已生成:', out)


if __name__ == '__main__':
    main()
