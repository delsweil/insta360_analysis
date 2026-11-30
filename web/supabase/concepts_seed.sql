-- Spielmodell-Seiten aus der PowerPoint. NUR EINMAL ausführen (löscht die Inhalte dieser Konzepte vorher), nachdem concepts.sql gelaufen ist.

insert into concept_pages (concept_id, published) values ('bb-k-dritter', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-dritter';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 0, 'text', $q$Das Konzept$q$, $q$$q$, $q$Mannschaftstaktische Fußballstrategie
Ziel: Überwindung der gegnerischen Verteidigung
Wann? Verteidiger blockiert den direkten Passweg zum Angreifer
Wie?
  Zweiter Spieler als Wandspieler eingesetzt
  Umweg-Pass an den dritten Spieler ermöglicht Raum und Zeit
  Schnelle Spielfortsetzung und Blick auf das gegnerische Tor
Erfolgsfaktoren: Positionierung der Spieler, Passwinkel, Körperstellungen, präzises Passspiel$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 1, 'image', $q$$q$, $q$/spielmodell/bb-k-dritter-1.png$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 2, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 3, 'text', $q$Im Training$q$, $q$$q$, $q$2 + 1 GG 2 + 1 (“Box Game”)
Kontaktspieler hat eine Berührung
Tor über Wandspieler == 2Pkte
Spiel über den Dritten == 3Pkte
Freiheit zum Spielen (Bolzplatz nah)
Ermutigt zu Bewusstsein und Kreativität
Entscheidungen treffen$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 4, 'image', $q$$q$, $q$/spielmodell/bb-k-dritter-2.png$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dritter', 5, 'video', $q$Im Training – Clip 1$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-durch-ketten', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-durch-ketten';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 0, 'text', $q$Das Konzept$q$, $q$$q$, $q$Den Ball so zu manipulieren, dass eine Lücke in der gegnerischen Verteidigungslinie entsteht, die unsere Verteidiger und Mittelfeldspieler oder Ihre Mittelfeldspieler und Angreifer trennt. Wenn die Lücke da ist, versuchen wir, den Ball durchzuspielen.
Erfolgsfaktoren: Positionierung der Spieler, Passwinkel, Körperstellungen, präzises Passspiel$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 1, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 2, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 3, 'video', $q$Im Spiel – Clip 3$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 4, 'text', $q$Im Training$q$, $q$$q$, $q$Setup (Der Fokus kann sich ändern, um verschiedene Konzepte zu lehren)
4 gg 2 Umschaltrondo 3 Teams, jeweils 4 Spieler
Das Team in der Mitte (grün) verteidigt, das bedeutet, dass 2 Spieler angreifen und 2 Spieler sich verschieben, um den Ball zurückzugewinnen und im schlimmsten Fall zu verhindern, dass der Ball durch die Linie gespielt wird.
Nach 4 Pässen kann das im Besitz befindliche Team die Linie durchbrechen.$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 5, 'text', $q$Coaching Points$q$, $q$$q$, $q$Coaching points:
Bewegung zur Schaffung von Raum und Passlinien
Scannen, um Chancen und Gefahren zu erkennen
Entscheidungsfindung
Körperform, um anzunehmen / zu kommunizieren$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 6, 'image', $q$$q$, $q$/spielmodell/bb-k-durch-ketten-1.png$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-durch-ketten', 7, 'video', $q$Im Training – Clip 1$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-verlagerung', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-verlagerung';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 0, 'text', $q$Das Konzept$q$, $q$$q$, $q$Eine Überzahl auf einer Seite oder in einem Bereich des Spielfelds wird geschaffen, indem die gegnerische Mannschaft eingesogen wird, bevor das Spiel schnell umgestellt wird, um auf der anderen Seite des Spielfelds einen Vorteil zu schaffen.
Dies kann dazu dienen, die Abwehr zu verunsichern oder idealerweise eine 2-gegen-1- oder 1-gegen-1-Situation zu schaffen, um auszunutzen.
Erfolgsfaktoren:
Sicher im Umgang mit dem Ball in engen Räumen
Einen Spieler als Drehpunkt einsetzen, um die Verlagerung zu erleichtern$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 1, 'image', $q$$q$, $q$/spielmodell/bb-k-verlagerung-1.jpg$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 2, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 3, 'text', $q$Das Konzept$q$, $q$$q$, $q$Die Idee ist, so zu spielen, dass der Gegner auf eine Seite gesaugt wird. Wir müssen Wege finden, die gegnerischen Spieler so zu kontrollieren, dass sie uns eine Überzahl oder eine qualitative Überlegenheit auf der anderen Seite des Spielfelds überlassen. Dann müssen wir den Ball schnell auf diese andere Seite bringen, um diese Situation auszunutzen.$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 4, 'image', $q$$q$, $q$/spielmodell/bb-k-verlagerung-2.jpg$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 5, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 6, 'image', $q$$q$, $q$/spielmodell/bb-k-verlagerung-3.jpg$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 7, 'image', $q$$q$, $q$/spielmodell/bb-k-verlagerung-4.jpg$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 8, 'video', $q$Im Spiel – Clip 3$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 9, 'video', $q$Im Spiel – Clip 4$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 10, 'video', $q$Im Spiel – Clip 5$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 11, 'video', $q$Im Spiel – Clip 6$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 12, 'video', $q$Im Spiel – Clip 7$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 13, 'video', $q$Im Spiel – Clip 8$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-verlagerung', 14, 'video', $q$Im Spiel – Clip 9$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-dreiecke', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-dreiecke';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dreiecke', 0, 'text', $q$Das Konzept$q$, $q$$q$, $q$Ziel: Überzahl und Durchdringung in breiten Spielfeldbereichen schaffen.
Isolation des gegnerischen Flügelstürmers/Außenverteidigers
Zieht Innenverteidiger an und schafft Lücken zwischen ihnen.
Breite Dreiecke können Räume nahe der Seitenlinie oder im Halbfeld durchdringen.$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dreiecke', 1, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-dreiecke', 2, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-bahnen', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-bahnen';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-bahnen', 0, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-bahnen', 1, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-halbraum', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-halbraum';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-halbraum', 0, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-laeufe-tiefe', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-laeufe-tiefe';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-laeufe-tiefe', 0, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-laeufe-tiefe', 1, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);

insert into concept_pages (concept_id, published) values ('bb-k-1gg1', true) on conflict (concept_id) do update set published = true;
delete from concept_items where concept_id = 'bb-k-1gg1';
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-1gg1', 0, 'video', $q$Im Spiel – Clip 1$q$, $q$$q$, $q$$q$);
insert into concept_items (concept_id, position, kind, title, url, body) values ('bb-k-1gg1', 1, 'video', $q$Im Spiel – Clip 2$q$, $q$$q$, $q$$q$);
