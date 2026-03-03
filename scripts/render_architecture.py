#!/usr/bin/env python3
"""
Render architecture diagram from DOT file to PNG, PDF, and SVG.
Falls back to online rendering if local graphviz is not installed.

Usage:
    python scripts/render_architecture.py
"""

import os
import requests
from urllib.parse import quote


def render_diagram_local(dot_file_path: str, output_formats=['png', 'pdf', 'svg']):
    """
    Render graphviz DOT file locally (requires graphviz system package).
    """
    try:
        from graphviz import Source
        
        if not os.path.exists(dot_file_path):
            print(f"Error: {dot_file_path} not found")
            return False
        
        # Read DOT file
        with open(dot_file_path, 'r', encoding='utf-8') as f:
            dot_code = f.read()
        
        # Create Source object
        source = Source(dot_code, format='png')
        
        # Get output directory
        output_dir = os.path.dirname(dot_file_path)
        output_base = os.path.join(output_dir, 'architecture')
        
        print(f"Rendering from: {dot_file_path}")
        print(f"Output directory: {output_dir}")
        
        # Render to each format
        for fmt in output_formats:
            try:
                print(f"Rendering to {fmt.upper()}...", end=' ')
                source.format = fmt
                rendered_path = source.render(output_base, cleanup=True)
                print(f"✓ {rendered_path}")
            except Exception as e:
                print(f"✗ Error: {e}")
                return False
        
        print("\nDone! Rendered files:")
        for fmt in output_formats:
            output_file = f"{output_base}.{fmt}"
            if os.path.exists(output_file):
                size_kb = os.path.getsize(output_file) / 1024
                print(f"  - {output_file} ({size_kb:.1f} KB)")
        
        return True
    
    except Exception as e:
        print(f"Local rendering failed: {e}")
        return False


def render_diagram_online(dot_file_path: str, output_dir: str = None):
    """
    Render diagram using online service (GraphvizOnline/Kroki API).
    """
    if not os.path.exists(dot_file_path):
        print(f"Error: {dot_file_path} not found")
        return False
    
    if output_dir is None:
        output_dir = os.path.dirname(dot_file_path)
    
    # Read DOT file
    with open(dot_file_path, 'r', encoding='utf-8') as f:
        dot_code = f.read()
    
    print(f"Rendering using online Kroki API...")
    print(f"Output directory: {output_dir}")
    
    # Use Kroki API (https://kroki.io/)
    kroki_url = "https://kroki.io/graphviz/svg"
    
    try:
        # Render to SVG (base format supported by all online services)
        print(f"Rendering to SVG...", end=' ')
        response = requests.post(kroki_url, data=dot_code, timeout=10)
        response.raise_for_status()
        
        svg_path = os.path.join(output_dir, 'architecture.svg')
        with open(svg_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"✓ {svg_path}")
        
        # Also save PNG via Kroki
        kroki_png_url = "https://kroki.io/graphviz/png"
        print(f"Rendering to PNG...", end=' ')
        response = requests.post(kroki_png_url, data=dot_code, timeout=10)
        response.raise_for_status()
        
        png_path = os.path.join(output_dir, 'architecture.png')
        with open(png_path, 'wb') as f:
            f.write(response.content)
        size_kb = len(response.content) / 1024
        print(f"✓ {png_path} ({size_kb:.1f} KB)")
        
        print("\nNote: PDF rendering requires local graphviz installation.")
        print("To render PDF locally, install graphviz:")
        print("  Windows: Download from https://graphviz.org/download/")
        print("  macOS: brew install graphviz")
        print("  Linux: sudo apt-get install graphviz")
        
        return True
    
    except requests.exceptions.RequestException as e:
        print(f"✗ Online rendering failed: {e}")
        return False


if __name__ == '__main__':
    dot_path = 'docs/figures/architecture.dot'
    output_dir = os.path.dirname(dot_path)
    
    # Try local rendering first
    success = render_diagram_local(dot_path, output_formats=['png', 'pdf', 'svg'])
    
    # Fall back to online if local fails
    if not success:
        print("\n" + "="*60)
        print("Attempting online rendering (no local graphviz needed)...")
        print("="*60 + "\n")
        render_diagram_online(dot_path, output_dir)
