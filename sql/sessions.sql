WITH ticks AS (
    SELECT visitorid, ts, groupUniqArrayIf(itemid, event='view') AS views
    FROM rr.events
    GROUP BY visitorid, ts
), gaps AS (
    SELECT *, lagInFrame(ts,1,ts) OVER w AS prev,
        sum(length(views)) OVER w - length(views) AS history
    FROM ticks
    WINDOW w AS (PARTITION BY visitorid ORDER BY ts ROWS UNBOUNDED PRECEDING)
), numbered AS (
    SELECT *, sum(ts-prev >= 1800000) OVER
        (PARTITION BY visitorid ORDER BY ts ROWS UNBOUNDED PRECEDING) AS sid
    FROM gaps
), sessions AS (
    SELECT visitorid, sid, min(ts) AS anchor, argMin(history,ts) AS past,
        argMin(views,ts) AS first_items,
        arraySort(x -> x.1, groupArray((ts,views))) AS timeline
    FROM numbered WHERE notEmpty(views) GROUP BY visitorid,sid
)
SELECT visitorid, sid, anchor, past, length(first_items) AS width, first_items[1] AS itemid,
    arrayFirst(x -> x.1 > anchor AND x.1 <= anchor+1800000
        AND arrayExists(i -> i != first_items[1],x.2), timeline).2 AS next_items
FROM sessions
