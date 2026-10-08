import json
import argparse
import random
import os

def main():
    # 1. Parse command line arguments
    parser = argparse.ArgumentParser(description="Update AlphaFold3 JSON config.")
    parser.add_argument("-i", "--input", required=True, help="Path to input JSON file")
    parser.add_argument("-n", "--name", required=True, help="Name to set in the JSON")
    parser.add_argument("-o", "--output", required=True, help="Output directory path")
    args = parser.parse_args()

    # 2. Generate a random seed between 0 and 2^32 - 1
    # AlphaFold usually expects a list of integers
    random_seed = random.randint(0, (2**32) - 1)

    # 3. Read the input JSON file
    try:
        with open(args.input, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file '{args.input}' not found.")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from '{args.input}'.")
        exit(1)

    # 4. Update the specific fields
    data['name'] = args.name
    data['modelSeeds'] = [random_seed]

    # 5. Handle output directory and file path
    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)
    
    # Save using the original filename in the new output directory
    # filename = os.path.basename(args.input)
    output_path = os.path.join(args.output, f'{args.name}.json')

    # 6. Write the modified JSON
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Success! Name: '{args.name}', Seed: {random_seed}")
    print(f"File saved to: {output_path}")

if __name__ == "__main__":
    main()