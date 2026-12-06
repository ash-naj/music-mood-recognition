# STEP 2
# in this script we merge the arousal and valence csv files

FOLDER <- "data/deam/annotations/annotations averaged per song"
OUT    <- "data/labels"



# one row per song, one column per 0.5 s step: "sample_15000ms", "sample_15500ms", ...
valence <- read.csv(file.path(FOLDER, "dynamic (per second annotations)/valence.csv"))
arousal <- read.csv(file.path(FOLDER, "dynamic (per second annotations)/arousal.csv"))

# drops the song_id column
valence_values <- as.matrix(valence[, -1])
arousal_values <- as.matrix(arousal[, -1])

dynamic_rows <- list()                        # create a variable for each of the songs
n_steps <- numeric(nrow(valence))             # create a vector of 1802 size [nrow(valence) = 1802] that holds how many 0.5 second long label the song has

# this 
for (i in 1:nrow(valence)) {
  song_id <- valence$song_id[i]

  v_row <- valence_values[i, ]                # this song's valence values, named by column
  a_row <- arousal_values[i, ]                # this song's arousal values
  v_row <- v_row[!is.na(v_row)]               # remove the empty cells at the end
  a_row <- a_row[!is.na(a_row)]

  # the two curves can differ by one step at the end: keep only steps that have both
  length <- min(length(v_row), length(a_row))
  n_steps[i] <- length

  column <- names(v_row)[1:length]                             # e.g. "sample_15500ms"
  time_s <- as.numeric(gsub("sample_|ms", "", column)) / 1000  # "sample_15500ms" -> 15500 -> 15.5 seconds

  dynamic_rows[[i]] <- data.frame(song_id = song_id, time_s = time_s,
                                  valence = v_row[1:length], arousal = a_row[1:length])
}

dynamic <- do.call(rbind, dynamic_rows)       # stack the per-song tables into one long table
rownames(dynamic) <- NULL

# ---------------------------------------------------------------- 2. one rating per song

parts <- list()
for (path in sort(Sys.glob(file.path(FOLDER, "song_level/static_annotations_averaged_songs_*.csv")))) {
  table <- read.csv(path, check.names = FALSE)   # check.names = FALSE: keep the names as they are...
  names(table) <- trimws(names(table))           # ...then remove the leading space: " valence_mean"
  parts[[path]] <- table[c("song_id", "valence_mean", "valence_std", "arousal_mean", "arousal_std")]
}
songs <- do.call(rbind, parts)

# the song-level ratings are on a 1...9 scale, the curves on -1...+1: bring them to -1...+1
# (5 is the middle of 1...9, and 4 is the distance from the middle to either end)
songs$valence_mean <- (songs$valence_mean - 5) / 4
songs$arousal_mean <- (songs$arousal_mean - 5) / 4
songs$valence_std  <- songs$valence_std / 4     # a spread only gets divided, not shifted
songs$arousal_std  <- songs$arousal_std / 4
songs[2:5] <- round(songs[2:5], 6)               # removes float noise such as -0.42500000000000004

songs <- songs[match(valence$song_id, songs$song_id), ]   # same song order as the curves
songs$n_steps   <- n_steps                                 # how many 0.5 s labels each song has
songs$full_song <- songs$song_id > 2000                    # IDs 2001-2058 are full songs, the rest 45 s excerpts

# ---------------------------------------------------------------- 3. save

dir.create(OUT, showWarnings = FALSE)
write.csv(dynamic, file.path(OUT, "dynamic_labels.csv"), row.names = FALSE, quote = FALSE)
write.csv(songs,   file.path(OUT, "song_labels.csv"),    row.names = FALSE, quote = FALSE)

cat(nrow(songs), "songs,", nrow(dynamic), "labelled 0.5 s steps, saved in", OUT, "\n")
