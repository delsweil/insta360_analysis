-- Konzeptkarten (Ballbesitz, Ohne Ball) im Ausbildungsmodul. Voraussetzung: concepts.sql ist gelaufen. Einmal ausführen.

-- 1. Neuer Eintragstyp "map" erlauben (wiederholbar).
alter table education_items drop constraint if exists education_items_kind_check;
alter table education_items add constraint education_items_kind_check check (kind in ('video', 'slides', 'link', 'text', 'map'));

-- 2. Beide Karten an den Anfang des Moduls setzen (nur einmal ausführen, sonst entstehen Doubletten).
update education_items set position = position + 2 where module_id = 'ab5ae6de-4d78-4225-950d-5247fe56c5a8';
insert into education_items (module_id, position, kind, title, url, body) values
  ('ab5ae6de-4d78-4225-950d-5247fe56c5a8', 0, 'map', 'Konzepte: Im Ballbesitz', 'ballbesitz', 'Tippe auf ein Konzept, um Erklärung, Videos und Übungen zu sehen.'),
  ('ab5ae6de-4d78-4225-950d-5247fe56c5a8', 1, 'map', 'Konzepte: Ohne Ball', 'ohneball', '');
