"""Use native Word for PDF conversion and the packaged DOCX renderer for PNG QA."""
from pathlib import Path
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / '.cache/codex-runtimes/codex-primary-runtime'
SKILL = Path.home() / '.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['PATH'] = str(RUNTIME / 'dependencies/native/poppler/Library/bin') + os.pathsep + os.environ['PATH']
    spec = importlib.util.spec_from_file_location('packaged_docx_renderer', SKILL / 'render_docx.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    def native_word_pdf(doc_path, user_profile, convert_tmp_dir, stem, verbose=False):
        pdf = Path(convert_tmp_dir) / (stem + '.pdf')
        short_doc = Path(convert_tmp_dir) / 'paper.docx'
        shutil.copy2(doc_path, short_doc)
        result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', str(ROOT / 'scripts/render_paper_word.ps1'), '-InputDocument', str(short_doc),
            '-OutputPdf', str(pdf)], text=True, capture_output=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return str(pdf), 'Rendered with native Microsoft Word in read-only mode'

    renderer.convert_to_pdf = native_word_pdf
    sys.argv = ['render_docx.py', str(args.document.resolve()), '--output_dir', str(args.output.resolve()), '--emit_pdf', '--dpi', '130']
    renderer.main()
