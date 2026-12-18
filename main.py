# Fast multi-source Dijkstra using flat-array adjacency lists (prefix-sum counting sort) and packed integer heap entries to minimize comparison overhead under the 0.75s wall-time limit.
import sys, os, heapq

def solve():
    input_dir = "/input/"
    output_dir = "/output/"

    files = sorted(os.listdir(input_dir))
    if not files:
        return

    in_name = files[0]
    out_name = os.path.splitext(in_name)[0] + ".out"

    with open(os.path.join(input_dir, in_name), "r") as f:
        data = f.read()

    nums = [int(x) for x in data.split()]
    pos = 0

    out_lines = []

    T = nums[pos]; pos += 1

    for _ in range(T):
        N = nums[pos]; M = nums[pos + 1]; S = nums[pos + 2]; pos += 3

        hubs = []; _end = pos + S
        while pos < _end:
            hubs.append(nums[pos]); pos += 1

        # Packed heap entries: distance shifted left 13 bits + node; max node < 8192 fits.
        ENTRY_SHIFT = 13

        # Save start of edge data
        edge_start = pos

        # Count edges per node for flat-array adjacency
        deg = [0] * N
        for _ in range(M):
            u = nums[pos]; pos += 3
            deg[u] += 1

        # Compute prefix sums for offset array
        offset = [0] * (N + 1)
        s = 0
        for i in range(N):
            offset[i] = s
            s += deg[i]
        offset[N] = s

        # Allocate flat arrays
        tot_edges = offset[N]
        nxt = [0] * tot_edges if tot_edges else []
        wgt = [0] * tot_edges if tot_edges else []
        cur = list(offset[:N])

        # Restore pos and parse edges into flat arrays
        pos = edge_start
        for _ in range(M):
            u = nums[pos]; v = nums[pos + 1]; w = nums[pos + 2]; pos += 3
            ci = cur[u]
            nxt[ci] = v
            wgt[ci] = w
            cur[u] = ci + 1

        # Multi-source Dijkstra with packed heap entries (dist << SHIFT | node)
        INF = float('inf')
        dist = [INF] * N
        heap_entries = []
        for h in hubs:
            if dist[h] == INF:
                dist[h] = 0
                heapq.heappush(heap_entries, (0 << ENTRY_SHIFT) | h)

        while heap_entries:
            packed = heapq.heappop(heap_entries)
            d = packed >> ENTRY_SHIFT
            u = packed & ((1 << ENTRY_SHIFT) - 1)
            if d > dist[u]:
                continue
            for e in range(offset[u], offset[u + 1]):
                v = nxt[e]
                nd = d + wgt[e]
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap_entries, (nd << ENTRY_SHIFT) | v)

        rc = 0; sd = 0
        for i in range(N):
            di = dist[i]
            if di != INF:
                rc += 1
                sd += di

        out_lines.append("{} {}".format(rc, sd))

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, out_name), "w") as f:
        f.write("\n".join(out_lines) + "\n")

solve()
