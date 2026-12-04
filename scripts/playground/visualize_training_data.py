import json
import html
import argparse
from pathlib import Path


def create_html_visualization(json_file, output_file):
    """
    Create an HTML file to visualize LLM input/output pairs from a JSON file.
    
    Args:
        json_file: Path to the input JSON file
        output_file: Path to the output HTML file
    """
    # Read the JSON data
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # HTML template
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Training Data Visualization</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }
        .entry {
            background-color: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .metadata {
            background-color: #f8f9fa;
            padding: 10px;
            border-radius: 4px;
            margin-bottom: 15px;
            font-size: 14px;
        }
        .metadata span {
            margin-right: 15px;
            color: #666;
        }
        .metadata strong {
            color: #333;
        }
        .input-section, .output-section {
            margin: 10px 0;
        }
        .section-header {
            font-weight: bold;
            color: #2c5aa0;
            margin-bottom: 10px;
            font-size: 16px;
        }
        .content {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 4px;
            border-left: 4px solid #2c5aa0;
            white-space: pre-wrap;
            font-family: 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.5;
            overflow-x: auto;
        }
        .output-content {
            border-left-color: #28a745;
        }
        .stats {
            background-color: #e9ecef;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 30px;
            text-align: center;
        }
        .filter-controls {
            background-color: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            gap: 15px;
            align-items: center;
            flex-wrap: wrap;
        }
        .filter-controls input, .filter-controls select {
            padding: 8px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }
        .filter-controls button {
            padding: 8px 16px;
            background-color: #2c5aa0;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
        }
        .filter-controls button:hover {
            background-color: #1e3d6f;
        }
        .entry-number {
            color: #666;
            font-size: 14px;
            margin-bottom: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>LLM Training Data Visualization</h1>
        
        <div class="stats">
            <strong>Total Entries:</strong> {total_entries} | 
            <strong>Unique Videos:</strong> {unique_videos} | 
            <strong>Types:</strong> {types}
        </div>
        
        <div class="filter-controls">
            <input type="text" id="searchInput" placeholder="Search in content..." onkeyup="filterEntries()">
            <select id="videoFilter" onchange="filterEntries()">
                <option value="">All Videos</option>
                {video_options}
            </select>
            <select id="typeFilter" onchange="filterEntries()">
                <option value="">All Types</option>
                {type_options}
            </select>
            <button onclick="clearFilters()">Clear Filters</button>
        </div>
        
        <div id="entriesContainer">
            {entries}
        </div>
    </div>
    
    <script>
        function filterEntries() {{
            const searchTerm = document.getElementById('searchInput').value.toLowerCase();
            const videoFilter = document.getElementById('videoFilter').value;
            const typeFilter = document.getElementById('typeFilter').value;
            const entries = document.querySelectorAll('.entry');
            
            entries.forEach(entry => {{
                const content = entry.textContent.toLowerCase();
                const video = entry.dataset.video;
                const type = entry.dataset.type;
                
                const matchesSearch = !searchTerm || content.includes(searchTerm);
                const matchesVideo = !videoFilter || video === videoFilter;
                const matchesType = !typeFilter || type === typeFilter;
                
                entry.style.display = matchesSearch && matchesVideo && matchesType ? 'block' : 'none';
            }});
        }}
        
        function clearFilters() {{
            document.getElementById('searchInput').value = '';
            document.getElementById('videoFilter').value = '';
            document.getElementById('typeFilter').value = '';
            filterEntries();
        }}
    </script>
</body>
</html>
"""
    
    # Process entries
    entries_html = []
    unique_videos = set()
    types_count = {}
    
    for idx, entry in enumerate(data):
        # Extract metadata
        test_id = entry.get('test_id', 'N/A')
        entry_type = entry.get('type', 'N/A')
        video_id = entry.get('video_id', 'N/A')
        trial_idx = entry.get('trial_idx', 'N/A')
        segment_length = entry.get('segment_length', 'N/A')
        start_idx = entry.get('start_state_idx', 'N/A')
        end_idx = entry.get('end_state_idx', 'N/A')
        
        unique_videos.add(video_id)
        types_count[entry_type] = types_count.get(entry_type, 0) + 1
        
        # Escape content for HTML
        input_text = html.escape(entry.get('input', ''))
        output_text = html.escape(entry.get('output', ''))
        
        entry_html = f"""
        <div class="entry" data-video="{video_id}" data-type="{entry_type}">
            <div class="entry-number">Entry #{idx + 1}</div>
            <div class="metadata">
                <span><strong>Test ID:</strong> {test_id}</span>
                <span><strong>Type:</strong> {entry_type}</span>
                <span><strong>Video:</strong> {video_id}</span>
                <span><strong>Trial:</strong> {trial_idx}</span>
                <span><strong>Segment:</strong> {segment_length} steps ({start_idx} → {end_idx})</span>
            </div>
            <div class="input-section">
                <div class="section-header">Input:</div>
                <div class="content">{input_text}</div>
            </div>
            <div class="output-section">
                <div class="section-header">Output:</div>
                <div class="content output-content">{output_text}</div>
            </div>
        </div>
        """
        entries_html.append(entry_html)
    
    # Generate filter options
    video_options = '\n'.join([f'<option value="{v}">{v}</option>' for v in sorted(unique_videos)])
    type_options = '\n'.join([f'<option value="{t}">{t} ({count})</option>' for t, count in types_count.items()])
    
    # Format statistics
    types_str = ', '.join([f'{t}: {count}' for t, count in types_count.items()])
    
    # Fill in the template using replace to avoid issues with CSS braces
    html_content = html_content.replace('{total_entries}', str(len(data)))
    html_content = html_content.replace('{unique_videos}', str(len(unique_videos)))
    html_content = html_content.replace('{types}', types_str)
    html_content = html_content.replace('{video_options}', video_options)
    html_content = html_content.replace('{type_options}', type_options)
    html_content = html_content.replace('{entries}', ''.join(entries_html))
    
    # Write the HTML file
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"HTML visualization created: {output_file}")
    print(f"Total entries: {len(data)}")
    print(f"Unique videos: {len(unique_videos)}")
    print(f"Entry types: {types_str}")


def main():
    parser = argparse.ArgumentParser(description='Visualize LLM training data in HTML format')
    parser.add_argument('input', help='Input JSON file path')
    parser.add_argument('-o', '--output', help='Output HTML file path (default: input_visualization.html)')
    
    args = parser.parse_args()
    
    # Determine output filename
    if args.output:
        output_file = args.output
    else:
        input_path = Path(args.input)
        output_file = input_path.stem + '_visualization.html'
    
    # Create visualization
    create_html_visualization(args.input, output_file)


if __name__ == '__main__':
    main()