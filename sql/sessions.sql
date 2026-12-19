WITH ticks AS (
    SELECT visitorid, ts, groupUniqArrayIf(itemid, event='view') AS views,
        groupUniqArrayIf(itemid, event='addtocart') AS carts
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
    SELECT visitorid, sid, minIf(ts,notEmpty(views)) AS anchor,
        argMinIf(history,ts,notEmpty(views)) AS past,
        argMinIf(views,ts,notEmpty(views)) AS first_items,
        arraySort(x -> x.1, groupArray((ts,views,carts))) AS timeline
    FROM numbered GROUP BY visitorid,sid HAVING countIf(notEmpty(views))>0
)
SELECT visitorid, sid, anchor, past, length(first_items) AS width, first_items[1] AS itemid,
    arrayFirst(x -> x.1 > anchor AND x.1 <= anchor+1800000
        AND arrayExists(i -> i != first_items[1],x.2), timeline).2 AS next_items,
    arrayDistinct(arrayFilter(i -> i!=first_items[1],arrayFlatten(arrayMap(x -> x.3,
        arrayFilter(x -> x.1>anchor AND x.1<=anchor+1800000,timeline))))) AS cart
FROM sessions
