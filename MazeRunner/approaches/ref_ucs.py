"""A0 - Reference: textbook uniform-cost search (Dijkstra) through the Maze methods.

This is what a typical group would write. It is the correctness oracle for the tests
and the timing baseline: neighbors() and move_cost() for every edge, heapq with
(cost, counter, position) entries, dicts keyed by position, parent pointers.
"""


def student_agent(maze, start, goal):
    import heapq

    if not maze.is_free(start) or not maze.is_free(goal):
        return []
    if start == goal:
        return [start]

    dist = {start: 0}
    parent = {start: None}
    done = set()
    heap = [(0, 0, start)]
    counter = 1
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == goal:
            break
        for v in maze.neighbors(u):
            nd = d + maze.move_cost(u, v)
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, counter, v))
                counter += 1
    if goal not in done:
        return []
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path
