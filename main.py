from os import listdir


def repunit(k, fields):
    # An integer holding a 1 in the low bit of every k-bit field.
    rep = 1
    count = 1
    while count < fields:
        if count * 2 <= fields:
            rep |= rep << (k * count)
            count *= 2
        else:
            take = fields - count
            rep |= (rep & ((1 << (k * take)) - 1)) << (k * count)
            count = fields
    return rep


def cap_dp(items, cap, total_v):
    # Packed DP over capacities: field c holds the best value using
    # weight at most c.  One spare bit per field keeps the parallel
    # comparison from borrowing into the next field.
    k = total_v.bit_length() + 1
    fields = cap + 1
    rep = repunit(k, fields)
    high = rep << (k - 1)
    full = (1 << k) - 1
    dp = 0
    for w, v in items:
        cand = ((dp << (w * k)) + v * rep) & (-1 << (w * k))
        # High bit of each field where cand >= dp, expanded to a mask.
        t = ((cand | high) - dp) & high
        m = (t >> (k - 1)) * full
        dp ^= (dp ^ cand) & m
    return dp >> (k * cap)


def val_dp(items, cap, total_v, total_w):
    # Packed DP over values: field x holds the least weight reaching
    # value exactly x, or a sentinel above any real weight.
    inf = total_w + 1
    k = (inf + total_w).bit_length() + 1
    fields = total_v + 1
    rep = repunit(k, fields)
    high = rep << (k - 1)
    full = (1 << k) - 1
    lows = {}
    dp = inf * rep ^ inf
    for w, v in items:
        low = lows.get(v)
        if low is None:
            # Fields below v cannot use this item: keep them at the
            # sentinel so the parallel minimum leaves them alone.
            low = inf * repunit(k, v) if v else 0
            lows[v] = low
        cand = (((dp << (v * k)) + w * rep) & (-1 << (v * k))) | low
        # High bit of each field where dp >= cand, expanded to a mask.
        t = ((dp | high) - cand) & high
        m = (t >> (k - 1)) * full
        dp ^= (dp ^ cand) & m
    # Highest field whose weight fits: compare every field with cap
    # in parallel and take the topmost field that passes.
    t = ((cap * rep | high) - dp) & high
    return (t.bit_length() - 1) // k


def val_grouped(items, cap, total_v):
    # DP over values grouped by value.  Within a group the lightest
    # items are taken first, so the cost of taking t of them is a
    # convex prefix sum and each group's transition is a min-plus
    # convolution with a convex sequence, whose argmin is monotone:
    # divide and conquer evaluates it in linear time per group.
    # Returns None when there are too many distinct values for this
    # to beat the packed DP.
    groups = {}
    for w, v in items:
        group = groups.get(v)
        if group is None:
            groups[v] = [w]
        else:
            group.append(w)
    if len(groups) > 6:
        return None
    inf = cap + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for v, weights in groups.items():
        weights.sort()
        prefix = [0]
        running = 0
        for w in weights:
            running += w
            prefix.append(running)
        count = len(weights)
        ndp = [inf] * (total_v + 1)
        for r in range(v):
            if r > total_v:
                break
            max_j = (total_v - r) // v
            a = dp[r::v]
            b = [inf] * (max_j + 1)
            stack = [(0, max_j, 0, max_j)]
            while stack:
                jlo, jhi, slo, shi = stack.pop()
                if jlo > jhi:
                    continue
                j = (jlo + jhi) // 2
                s_lo = slo if slo > j - count else j - count
                s_hi = shi if shi < j else j
                best = 1 << 62
                best_s = s_lo
                for s in range(s_lo, s_hi + 1):
                    val = a[s] + prefix[j - s]
                    if val < best:
                        best = val
                        best_s = s
                b[j] = best if best <= cap else inf
                stack.append((jlo, j - 1, slo, best_s))
                stack.append((j + 1, jhi, best_s, shi))
            ndp[r::v] = b
        dp = ndp
    ans = total_v
    while dp[ans] > cap:
        ans -= 1
    return ans


def frontier(items, cap, work_limit):
    # Nondominated (weight, value) pairs, merged item by item.  This
    # is very fast while the frontier stays small, and gives up (by
    # returning None) once the work passes the limit, so the caller
    # can fall back to a method with a predictable cost.
    pairs = [(0, 0)]
    work = 0
    for w, v in items:
        work += len(pairs)
        if work > work_limit:
            return None
        shifted = [(x + w, y + v) for x, y in pairs if x + w <= cap]
        merged = []
        append = merged.append
        best = -1
        i = j = 0
        npairs = len(pairs)
        nshifted = len(shifted)
        while i < npairs and j < nshifted:
            a = pairs[i]
            b = shifted[j]
            if a[0] <= b[0]:
                pair = a
                i += 1
            else:
                pair = b
                j += 1
            if pair[1] > best:
                append(pair)
                best = pair[1]
        while i < npairs:
            pair = pairs[i]
            i += 1
            if pair[1] > best:
                append(pair)
                best = pair[1]
        while j < nshifted:
            pair = shifted[j]
            j += 1
            if pair[1] > best:
                append(pair)
                best = pair[1]
        pairs = merged
    return pairs[-1][1]


def mitm(items, cap):
    # Meet in the middle.  Each subset is one integer key holding its
    # weight above its value, so enumerating subsets is one list
    # doubling and sorting them is a plain integer sort.
    shift = sum(v for w, v in items).bit_length()
    vmask = (1 << shift) - 1
    half = len(items) // 2
    sides = []
    for part in (items[:half], items[half:]):
        keys = [0]
        for w, v in part:
            key = (w << shift) | v
            keys += [x + key for x in keys]
        keys.sort()
        kept_w = []
        kept_v = []
        best = -1
        cap_key = (cap + 1) << shift
        for key in keys:
            if key >= cap_key:
                break
            v = key & vmask
            if v > best:
                kept_w.append(key >> shift)
                kept_v.append(v)
                best = v
        sides.append((kept_w, kept_v))
    (left_w, left_v), (right_w, right_v) = sides
    ans = 0
    j = len(right_w) - 1
    for w, v in zip(left_w, left_v):
        allow = cap - w
        while right_w[j] > allow:
            j -= 1
        cand = v + right_v[j]
        if cand > ans:
            ans = cand
    return ans


def compress(items, cap):
    # For a small capacity many items share a weight; of those, only
    # the most valuable few that could ever fit together can matter.
    groups = {}
    for w, v in items:
        group = groups.get(w)
        if group is None:
            groups[w] = [v]
        else:
            group.append(v)
    kept = []
    for w, values in groups.items():
        room = cap // w
        if len(values) > room:
            values.sort(reverse=True)
            del values[room:]
        kept += [(w, v) for v in values]
    return kept


def solve(ws, vs, cap):
    if not ws or cap == 0:
        return 0
    if max(ws) <= cap:
        total_w = sum(ws)
        total_v = sum(vs)
        if total_w <= cap:
            return total_v
        if cap <= 200 and len(ws) > 600:
            # Bucket by weight directly: only the most valuable few
            # items of each weight can ever fit together.
            groups = [[] for _ in range(cap + 1)]
            for w, v in zip(ws, vs):
                if v:
                    groups[w].append(v)
            items = []
            for w in range(1, cap + 1):
                values = groups[w]
                room = cap // w
                if len(values) > room:
                    values.sort(reverse=True)
                    del values[room:]
                items += [(w, v) for v in values]
            return cap_dp(items, cap, total_v)
        items = [(w, v) for w, v in zip(ws, vs) if v]
    else:
        items = [(w, v) for w, v in zip(ws, vs) if w <= cap and v]
        if not items:
            return 0
        total_w = sum(w for w, v in items)
        total_v = sum(v for w, v in items)
        if total_w <= cap:
            return total_v
    n = len(items)
    if cap <= 120:
        if n > 600:
            items = compress(items, cap)
        return cap_dp(items, cap, total_v)
    cap_n = n
    if n > 600 and cap < n:
        cap_n = min(n, cap * cap.bit_length())
    cap_cost = cap_n * (cap + 1) * (total_v.bit_length() + 1)
    val_cost = n * (total_v + 1) * ((2 * total_w).bit_length() + 1)
    mitm_cost = (1 << ((n + 1) // 2)) * 350 if n <= 34 else 1 << 62
    if n <= 42 and cap_cost > 3000000 and val_cost > 3000000:
        ans = frontier(items, cap, 5000)
        if ans is not None:
            return ans
    if (cap_cost > 5000000 and cap_cost <= val_cost
            and 3 * total_w > n * cap):
        ans = frontier(items, cap, cap_cost // 1200)
        if ans is not None:
            return ans
    if cap_cost <= val_cost and cap_cost <= mitm_cost:
        if cap_n < n:
            items = compress(items, cap)
        return cap_dp(items, cap, total_v)
    if val_cost <= mitm_cost:
        if n >= 200 and total_v >= 800:
            ans = val_grouped(items, cap, total_v)
            if ans is not None:
                return ans
        return val_dp(items, cap, total_v, total_w)
    return mitm(items, cap)


def main(input_dir="/input", output_dir="/output"):
    name = listdir(input_dir)[0]
    with open(input_dir + "/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    pos = 1
    for _ in range(nums[0]):
        count = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * count
        out.append(solve(nums[pos:end:2], nums[pos + 1:end:2], cap))
        pos = end
    with open(output_dir + "/" + name[:-3] + ".out", "w") as f:
        f.write("\n".join(map(str, out)) + "\n")


if __name__ == "__main__":
    main()
