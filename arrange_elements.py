'''
This script processes HTML files to remove specific elements such as <header>, <nav>, and <div> elements with class names containing 'PALBanner_container'.
It also changes the HTML theme from 'dark' to 'light' by modifying the class attribute of the <html> tag.
Backups of the original files are created with a .bak extension unless the --no-backup
option is specified.
Usage:
    python arrange_elements.py <folder_or_file> [--no-backup] [--no-recursive]
Finds any <object> elements with aria-label "svg viewer" and removes the last appended <svg> child element.
'''


import os
import re
import argparse
from typing import Iterable

try:
    from bs4 import BeautifulSoup
except Exception:
    raise SystemExit("beautifulsoup4 is required. Install with: pip install beautifulsoup4")

def find_html_files(root: str, recursive: bool = True, exts: Iterable[str] = ('.html', '.htm')):
    if recursive:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(tuple(exts)):
                    yield os.path.join(dirpath, fn)
    else:
        for fn in os.listdir(root):
            if fn.lower().endswith(tuple(exts)):
                yield os.path.join(root, fn)

def process_file(path: str, backup: bool = True) -> int:
    """Remove header, nav and div[class*='PALBanner_container'] and set html class 'dark' -> 'light'.
    Returns number of removed nodes (headers/nav/divs). The html theme change is applied but not counted.
    """
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()

    soup = BeautifulSoup(text, "html.parser")

    removed = 0
    for obj in soup.find_all("object", attrs={"aria-label": "svg viewer"}):
        parent = obj.parent
        if parent is None:
            continue

        # collect direct-child svg elements using parent's contents (keeps order)
        child_svgs = [c for c in parent.contents if getattr(c, "name", None) == "svg"]

        if len(child_svgs) > 0:
            # remove the last appended svg
            child_svgs[-1].extract()  # use extract() to ensure it's removed from the tree
            removed += 1
    

    # remove header and nav tags
    for tag in soup.find_all(['header', 'nav']):
        tag.decompose()
        removed += 1

    # remove divs with class containing PALBanner_container (substring match)
    pattern = re.compile(r'PALBanner_container')
    for div in soup.find_all('div', class_=pattern):
        div.decompose()
        removed += 1

    # change html tag class "dark" -> "light"
    html_tag = soup.find('html')
    html_changed = False
    if html_tag and html_tag.has_attr('class'):
        cls = html_tag.get('class')
        if isinstance(cls, list):
            new_cls = []
            for c in cls:
                if c == 'dark':
                    new_cls.append('light')
                    html_changed = True
                else:
                    # also replace occurrences of the substring 'dark' inside a token, just in case
                    if 'dark' in c:
                        new_c = c.replace('dark', 'light')
                        new_cls.append(new_c)
                        if new_c != c:
                            html_changed = True
                    else:
                        new_cls.append(c)
            html_tag['class'] = new_cls
        else:
            # class as a single string
            new_cls = cls.replace('dark', 'light')
            if new_cls != cls:
                html_tag['class'] = new_cls
                html_changed = True

    modified = (removed > 0) or html_changed

    if modified:
        if backup:
            bak = path + ".bak"
            # write backup of original
            with open(bak, 'w', encoding='utf-8', errors='replace') as f:
                f.write(text)
        # write modified file
        with open(path, 'w', encoding='utf-8', errors='replace') as f:
            f.write(str(soup))
    return removed


def main():
    p = argparse.ArgumentParser(description="Remove header/nav/div[class*='PALBanner_container'] from HTML files.")
    p.add_argument('root', help="Folder (or file) to process")
    p.add_argument('--no-backup', dest='backup', action='store_false', help="Don't keep .bak backups")
    p.add_argument('--no-recursive', dest='recursive', action='store_false', help="Don't recurse into subfolders")
    args = p.parse_args()

    root = args.root
    files = []
    if os.path.isdir(root):
        files = list(find_html_files(root, recursive=args.recursive))
    elif os.path.isfile(root) and root.lower().endswith(('.html', '.htm')):
        files = [root]
    else:
        raise SystemExit("Provide a directory or an .html/.htm file")

    total = 0
    for fp in files:
        removed = process_file(fp, backup=args.backup)
        if removed:
            print(f"Modified: {fp} - removed {removed} nodes")
            total += 1
        else:
            # still may have been modified only by theme change
            # check if .bak exists to detect modification when removed==0
            if args.backup and os.path.exists(fp + ".bak"):
                print(f"Modified (theme change): {fp}")
                total += 1
            else:
                print(f"No changes: {fp}")

    print(f"Processed {len(files)} files, modified {total} files.")

if __name__ == "__main__":
    main()