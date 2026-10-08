import json
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="Update name in JSON template.")
    parser.add_argument("--template", required=True, help="Path to the template JSON file")
    parser.add_argument("--name", required=True, help="The new name to set in the JSON")
    parser.add_argument("--output", required=True, help="Path to save the generated JSON file")

    args = parser.parse_args()

    if not os.path.exists(args.template):
        print(f"Error: Template file not found: {args.template}")
        sys.exit(1)

    try:
        with open(args.template, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Update the name field (expects a list format)
        if isinstance(data, list) and len(data) > 0:
            data[0]['name'] = args.name
        else:
            print("Error: JSON structure is not a list or is empty.")
            sys.exit(1)

        # Write the updated JSON
        output_dir = os.path.dirname(args.output)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
        
        print(f"Success: Generated {args.output} with name='{args.name}'")

    except Exception as e:
        print(f"Error processing JSON: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
