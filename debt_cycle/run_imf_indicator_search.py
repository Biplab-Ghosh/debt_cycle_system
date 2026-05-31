

from debt_cycle.imf_ifs import IMFIFSClient

if __name__ == "__main__":
    client = IMFIFSClient()
    # Try a few keyword sets; you can tweak if results are huge.
    queries = [
        ["policy", "rate"],
        ["central", "bank", "rate"],
        ["money", "market", "rate"],
        ["discount", "rate"],
    ]

    for q in queries:
        print("\n=== Searching keywords:", q, "===\n")
        hits = client.search_indicators(q, max_results=25)
        print(hits.to_string(index=False))
