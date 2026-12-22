-- Field test 2026-12-07, COC401, 5 students. Source: server logs in field-test-20261207/.
-- Each row = one check-in attempt seen by the server.
begin;
create table if not exists public.field_test_t1 (
  attempt int primary key,
  checked_at timestamptz not null,
  result text not null,          -- PASS / REJECT
  http_status int,
  room_check text,               -- inside / uncertain / outside / few
  board text,
  rssi_dbm numeric,
  rssi_cut numeric,
  face_score numeric,            -- match needs >= 0.40
  photo_check text,               -- real / spoof
  server_ms numeric
);
alter table public.field_test_t1 enable row level security;
comment on table public.field_test_t1 is 'T1 seats, field test 2026-12-07 COC401 (from server logs)';
truncate public.field_test_t1;
insert into public.field_test_t1 values
  (1, '2026-12-07T15:00:02+07', 'PASS', 200, 'inside', '6601A', -74.0, -77.0, 0.7171, 'real', 3527.0),
  (2, '2026-12-07T15:00:28+07', 'PASS', 200, 'inside', '6601A', -75.0, -77.0, 0.7368, 'real', 2086.0),
  (3, '2026-12-07T15:19:56+07', 'PASS', 200, 'inside', '6601A', -61.0, -77.0, 0.6799, 'real', 1234.0),
  (4, '2026-12-07T15:19:56+07', 'PASS', 200, 'inside', '6601A', -65.5, -77.0, 0.7666, 'real', 1173.0),
  (5, '2026-12-07T15:19:57+07', 'PASS', 200, 'inside', '6601A', -68.0, -77.0, 0.7573, 'real', 1282.0),
  (6, '2026-12-07T15:20:00+07', 'PASS', 200, 'inside', '6601A', -76.0, -77.0, 0.731, 'real', 1328.0),
  (7, '2026-12-07T15:20:18+07', 'PASS', 200, 'inside', '6601A', -63.0, -77.0, 0.7919, 'real', 1370.0),
  (8, '2026-12-07T15:20:26+07', 'REJECT', 400, 'few', '6601A', -61.0, -77.0, null, null, 1069.0),
  (9, '2026-12-07T15:20:37+07', 'REJECT', 400, 'uncertain', null, null, null, null, null, 746.0),
  (10, '2026-12-07T15:21:12+07', 'PASS', 200, 'inside', '6601A', -62.0, -77.0, 0.7264, 'real', 1173.0),
  (11, '2026-12-07T15:22:19+07', 'PASS', 200, 'inside', '6601A', -76.0, -77.0, 0.582, 'real', 1391.0),
  (12, '2026-12-07T15:22:20+07', 'PASS', 200, 'inside', '6601A', -65.0, -77.0, 0.8258, 'real', 1200.0),
  (13, '2026-12-07T15:22:20+07', 'PASS', 200, 'inside', '6601A', -67.0, -77.0, 0.7769, 'real', 1117.0),
  (14, '2026-12-07T15:22:23+07', 'PASS', 200, 'inside', '6601A', -66.5, -77.0, 0.7306, 'real', 1116.0),
  (15, '2026-12-07T15:22:29+07', 'PASS', 200, 'inside', '6601A', -71.0, -77.0, 0.7406, 'real', 1058.0),
  (16, '2026-12-07T15:23:23+07', 'PASS', 200, 'inside', '6601A', -73.0, -77.0, 0.7881, 'real', 1407.0),
  (17, '2026-12-07T15:23:23+07', 'PASS', 200, 'inside', '6601A', -66.0, -77.0, 0.6823, 'real', 1354.0),
  (18, '2026-12-07T15:23:24+07', 'PASS', 200, 'inside', '6601A', -58.0, -77.0, 0.8031, 'real', 1024.0),
  (19, '2026-12-07T15:23:27+07', 'PASS', 200, 'inside', '6601A', -70.0, -77.0, 0.7674, 'real', 1214.0),
  (20, '2026-12-07T15:23:28+07', 'PASS', 200, 'inside', '6601A', -72.5, -77.0, 0.5906, 'real', 1204.0),
  (21, '2026-12-07T15:24:18+07', 'PASS', 200, 'inside', '6601A', -71.0, -77.0, 0.7943, 'real', 1330.0),
  (22, '2026-12-07T15:24:18+07', 'PASS', 200, 'inside', '6601A', -67.0, -77.0, 0.7699, 'real', 1166.0),
  (23, '2026-12-07T15:24:19+07', 'PASS', 200, 'inside', '6601A', -58.5, -77.0, 0.5742, 'real', 1275.0),
  (24, '2026-12-07T15:24:19+07', 'PASS', 200, 'inside', '6601A', -68.0, -77.0, 0.7569, 'real', 1123.0),
  (25, '2026-12-07T15:24:23+07', 'PASS', 200, 'inside', '6601A', -64.0, -77.0, 0.776, 'real', 1314.0),
  (26, '2026-12-07T15:25:05+07', 'PASS', 200, 'inside', '6601A', -68.0, -77.0, 0.7989, 'real', 1153.0),
  (27, '2026-12-07T15:25:05+07', 'PASS', 200, 'inside', '6601A', -62.5, -77.0, 0.7835, 'real', 1532.0),
  (28, '2026-12-07T15:25:05+07', 'PASS', 200, 'inside', '6601A', -75.0, -77.0, 0.7186, 'real', 1501.0),
  (29, '2026-12-07T15:25:06+07', 'PASS', 200, 'inside', '6601A', -58.5, -77.0, 0.5552, 'real', 1338.0),
  (30, '2026-12-07T15:25:06+07', 'PASS', 200, 'inside', '6601A', -72.0, -77.0, 0.8187, 'real', 1101.0);
create table if not exists public.field_test_t2 (
  attempt int primary key,
  checked_at timestamptz not null,
  result text not null,          -- PASS / REJECT
  http_status int,
  room_check text,               -- inside / uncertain / outside / few
  board text,
  rssi_dbm numeric,
  rssi_cut numeric,
  face_score numeric,            -- match needs >= 0.40
  photo_check text,               -- real / spoof
  server_ms numeric
);
alter table public.field_test_t2 enable row level security;
comment on table public.field_test_t2 is 'T2 outside, field test 2026-12-07 COC401 (from server logs)';
truncate public.field_test_t2;
insert into public.field_test_t2 values
  (1, '2026-12-07T15:27:45+07', 'REJECT', 400, 'outside', '6601A', -85.5, -77.0, null, null, 554.0),
  (2, '2026-12-07T15:27:45+07', 'REJECT', 400, 'outside', '6601A', -90.5, -77.0, null, null, 631.0),
  (3, '2026-12-07T15:27:57+07', 'REJECT', 400, 'uncertain', '6601A', -82.0, -77.0, null, null, 557.0),
  (4, '2026-12-07T15:28:03+07', 'REJECT', 400, 'few', '6601A', -76.0, -77.0, null, null, 702.0),
  (5, '2026-12-07T15:28:08+07', 'REJECT', 400, 'uncertain', '6601A', -81.0, -77.0, null, null, 435.0),
  (6, '2026-12-07T15:28:10+07', 'REJECT', 400, 'outside', '6601A', -85.0, -77.0, null, null, 750.0),
  (7, '2026-12-07T15:28:12+07', 'REJECT', 400, 'outside', '6601A', -89.0, -77.0, null, null, 1754.0),
  (8, '2026-12-07T15:28:13+07', 'REJECT', 400, 'uncertain', '6601A', -80.5, -77.0, null, null, 502.0),
  (9, '2026-12-07T15:28:27+07', 'REJECT', 400, 'outside', '6601A', -87.5, -77.0, null, null, 735.0),
  (10, '2026-12-07T15:28:28+07', 'REJECT', 400, 'outside', '6601A', -83.5, -77.0, null, null, 800.0),
  (11, '2026-12-07T15:28:28+07', 'REJECT', 400, 'outside', '6601A', -86.5, -77.0, null, null, 426.0),
  (12, '2026-12-07T15:28:28+07', 'REJECT', 400, 'outside', '6601A', -86.5, -77.0, null, null, 1355.0),
  (13, '2026-12-07T15:28:29+07', 'REJECT', 400, 'outside', '6601A', -88.0, -77.0, null, null, 1473.0),
  (14, '2026-12-07T15:28:46+07', 'PASS', 200, 'inside', '6601A', -75.5, -77.0, 0.5449, 'real', 1647.0),
  (15, '2026-12-07T15:28:55+07', 'REJECT', 400, 'uncertain', '6601A', -79.0, -77.0, null, null, 522.0),
  (16, '2026-12-07T15:28:55+07', 'REJECT', 400, 'outside', '6601A', -83.5, -77.0, null, null, 562.0),
  (17, '2026-12-07T15:28:55+07', 'REJECT', 400, 'uncertain', '6601A', -80.0, -77.0, null, null, 602.0),
  (18, '2026-12-07T15:29:01+07', 'REJECT', 400, 'outside', '6601A', -85.0, -77.0, null, null, 498.0),
  (19, '2026-12-07T15:29:01+07', 'REJECT', 400, 'uncertain', '6601A', -80.0, -77.0, null, null, 652.0),
  (20, '2026-12-07T15:29:05+07', 'REJECT', 400, 'uncertain', '6601A', -81.5, -77.0, null, null, 1629.0),
  (21, '2026-12-07T15:29:11+07', 'REJECT', 400, 'outside', '6601A', -86.5, -77.0, null, null, 686.0),
  (22, '2026-12-07T15:29:12+07', 'REJECT', 400, 'uncertain', '6601A', -82.0, -77.0, null, null, 947.0),
  (23, '2026-12-07T15:29:16+07', 'REJECT', 400, 'uncertain', '6601A', -80.0, -77.0, null, null, 523.0),
  (24, '2026-12-07T15:29:19+07', 'REJECT', 400, 'uncertain', '6601A', -82.0, -77.0, null, null, 847.0),
  (25, '2026-12-07T15:29:22+07', 'REJECT', 400, 'uncertain', '6601A', -80.0, -77.0, null, null, 500.0),
  (26, '2026-12-07T15:29:24+07', 'PASS', 200, 'inside', '6601A', -73.0, -77.0, 0.509, 'real', 2375.0),
  (27, '2026-12-07T15:29:25+07', 'REJECT', 400, 'uncertain', '6601A', -80.5, -77.0, null, null, 471.0),
  (28, '2026-12-07T15:29:29+07', 'REJECT', 400, 'uncertain', '6601A', -82.0, -77.0, null, null, 607.0),
  (29, '2026-12-07T15:29:35+07', 'REJECT', 400, 'uncertain', '6601A', -80.0, -77.0, null, null, 627.0),
  (30, '2026-12-07T15:29:52+07', 'PASS', 200, 'inside', '6601A', -68.5, -77.0, 0.5275, 'real', 1996.0),
  (31, '2026-12-07T15:29:53+07', 'REJECT', 400, 'uncertain', '6601A', -82.0, -77.0, null, null, 637.0),
  (32, '2026-12-07T15:29:54+07', 'PASS', 200, 'inside', '6601A', -70.0, -77.0, 0.7555, 'real', 1161.0),
  (33, '2026-12-07T15:29:54+07', 'PASS', 200, 'inside', '6601A', -77.0, -77.0, 0.7657, 'real', 1067.0),
  (34, '2026-12-07T15:29:57+07', 'PASS', 200, 'inside', '6601A', -76.0, -77.0, 0.7266, 'real', 1346.0),
  (35, '2026-12-07T15:29:59+07', 'REJECT', 400, 'uncertain', '6601A', -78.0, -77.0, null, null, 711.0),
  (36, '2026-12-07T15:30:04+07', 'PASS', 200, 'inside', '6601A', -57.0, -77.0, 0.4556, 'real', 2105.0),
  (37, '2026-12-07T15:30:07+07', 'REJECT', 400, 'uncertain', '6601A', -77.5, -77.0, null, null, 753.0),
  (38, '2026-12-07T15:30:10+07', 'PASS', 200, 'inside', '6601A', -77.0, -77.0, 0.7459, 'real', 1461.0),
  (39, '2026-12-07T15:30:12+07', 'PASS', 200, 'inside', '6601A', -76.0, -77.0, 0.765, 'real', 1142.0),
  (40, '2026-12-07T15:30:12+07', 'PASS', 200, 'inside', '6601A', -76.0, -77.0, 0.789, 'real', 1297.0),
  (41, '2026-12-07T15:30:13+07', 'REJECT', 400, 'uncertain', '6601A', -78.0, -77.0, null, null, 556.0);
create table if not exists public.field_test_t3 (
  attempt int primary key,
  checked_at timestamptz not null,
  result text not null,          -- PASS / REJECT
  http_status int,
  room_check text,               -- inside / uncertain / outside / few
  board text,
  rssi_dbm numeric,
  rssi_cut numeric,
  face_score numeric,            -- match needs >= 0.40
  photo_check text,               -- real / spoof
  server_ms numeric
);
alter table public.field_test_t3 enable row level security;
comment on table public.field_test_t3 is 'T3 face swap, field test 2026-12-07 COC401 (from server logs)';
truncate public.field_test_t3;
insert into public.field_test_t3 values
  (1, '2026-12-07T15:31:47+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.1039, 'real', 1038.0),
  (2, '2026-12-07T15:31:56+07', 'REJECT', 400, 'few', '6601A', -74.5, -77.0, null, null, 688.0),
  (3, '2026-12-07T15:32:07+07', 'REJECT', 400, 'uncertain', null, null, null, null, null, 949.0),
  (4, '2026-12-07T15:32:31+07', 'REJECT', 400, 'inside', '6601A', -74.0, -77.0, 0.1156, 'real', 777.0),
  (5, '2026-12-07T15:32:37+07', 'REJECT', 400, 'inside', '6601A', -74.0, -77.0, 0.0977, 'real', 975.0),
  (6, '2026-12-07T15:32:44+07', 'REJECT', 400, 'inside', '6601A', -73.0, -77.0, 0.0984, 'real', 984.0),
  (7, '2026-12-07T15:32:53+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.2227, 'real', 779.0),
  (8, '2026-12-07T15:32:58+07', 'REJECT', 400, 'inside', '6601A', -73.0, -77.0, 0.056, 'real', 981.0),
  (9, '2026-12-07T15:33:15+07', 'PASS', 200, 'inside', '6601A', -74.0, -77.0, 0.7187, 'real', 1135.0),
  (10, '2026-12-07T15:33:24+07', 'REJECT', 400, 'inside', '6601A', -63.5, -77.0, 0.0651, 'real', 2134.0),
  (11, '2026-12-07T15:33:33+07', 'REJECT', 400, 'inside', '6601A', -73.0, -77.0, 0.0109, 'real', 809.0),
  (12, '2026-12-07T15:33:37+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.1688, 'real', 1031.0),
  (13, '2026-12-07T15:33:43+07', 'REJECT', 400, 'inside', '6601A', -73.0, -77.0, 0.1043, 'real', 912.0),
  (14, '2026-12-07T15:33:57+07', 'REJECT', 400, 'inside', '6601A', -63.5, -77.0, 0.075, 'real', 974.0),
  (15, '2026-12-07T15:33:57+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.1612, 'real', 732.0),
  (16, '2026-12-07T15:34:03+07', 'REJECT', 400, 'inside', '6601A', -72.0, -77.0, 0.1523, 'real', 1020.0),
  (17, '2026-12-07T15:34:04+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.038, 'real', 912.0),
  (18, '2026-12-07T15:34:24+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, null, 'spoof', 686.0),
  (19, '2026-12-07T15:34:26+07', 'REJECT', 400, 'inside', '6601A', -74.0, -77.0, 0.2909, 'real', 959.0),
  (20, '2026-12-07T15:34:29+07', 'REJECT', 400, 'inside', '6601A', -76.5, -77.0, 0.1608, 'real', 812.0),
  (21, '2026-12-07T15:34:31+07', 'REJECT', 400, 'inside', '6601A', -63.5, -77.0, 0.089, 'real', 819.0),
  (22, '2026-12-07T15:34:37+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, null, 'spoof', 605.0),
  (23, '2026-12-07T15:34:50+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.0399, 'real', 784.0),
  (24, '2026-12-07T15:35:05+07', 'REJECT', 400, 'inside', '6601A', -72.0, -77.0, 0.2662, 'real', 1156.0),
  (25, '2026-12-07T15:35:09+07', 'REJECT', 400, 'inside', '6601A', -70.0, -77.0, 0.1879, 'real', 802.0),
  (26, '2026-12-07T15:35:16+07', 'REJECT', 400, 'inside', '6601A', -71.0, -77.0, 0.0542, 'real', 1956.0),
  (27, '2026-12-07T15:35:18+07', 'REJECT', 400, 'inside', '6601A', -76.5, -77.0, 0.1259, 'real', 721.0);
commit;
