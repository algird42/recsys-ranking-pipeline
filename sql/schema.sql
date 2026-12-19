CREATE DATABASE IF NOT EXISTS rr;
CREATE TABLE rr.events (ts Int64, visitorid UInt32, event LowCardinality(String), itemid UInt32, transactionid String) ENGINE=MergeTree ORDER BY (visitorid,ts,itemid);
CREATE TABLE rr.properties (ts Int64, itemid UInt32, property LowCardinality(String), value String) ENGINE=MergeTree ORDER BY (itemid,property,ts);
CREATE TABLE rr.categories (categoryid UInt32, parentid String) ENGINE=MergeTree ORDER BY categoryid;
