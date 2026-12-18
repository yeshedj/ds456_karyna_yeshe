#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| include: false
library(tidyverse)

to_pct <- function(x) {
  vals <- as.numeric(str_remove(as.character(x), "%"))
  if (max(vals, na.rm = TRUE) <= 1.0) {
    vals <- vals * 100
  }
  vals
}

theme_slides <- theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 15, margin = margin(b = 8)),
    panel.grid.minor = element_blank(),
    legend.position = "right"
  )
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#| message: false
library(tidyverse)
library(tidymodels)
library(glmnet)
library(reshape2)   # melt() for the PCA loadings
#
#
#
# The aphasia spreadsheets have more columns than the control ones,
# so each file is trimmed to the same columns before stacking.
demo_cols <- c("Participant.ID", "Age.at.Testing", "Gender", "Race", "Years.of.Education",
               "Primary.Language", "Knows.Cinderella")

read_aphasia_demo <- function(path, visit) {
  read.csv(path) %>%
    mutate(Aphasia.Category = `Aphasia.Category....Clin.Impression`,
           Aphasia.Type = `Aphasia.Type...Clin.Impression....Boston`) %>%
    mutate(across(c(Age.at.Testing, Years.of.Education), as.numeric)) %>%
    select(all_of(demo_cols), Aphasia.Duration, Aphasia.Category, Aphasia.Type,
           Apraxia.of.Speech, Dysarthria, Depression) %>%
    mutate(control = FALSE, visit = visit)
}

read_control_demo <- function(path, visit) {
  read.csv(path) %>%
    mutate(across(c(Age.at.Testing, Years.of.Education), as.numeric)) %>%
    select(all_of(demo_cols)) %>%
    mutate(control = TRUE, visit = visit)
}

# IDs are typed inconsistently across files (case, spaces, a "nerual" typo)
clean_id <- function(id) {
  id %>% str_to_lower() %>% str_trim() %>% str_remove_all("\\s") %>% str_replace("^nerual", "neural")
}

all_demographics <- bind_rows(
  read_aphasia_demo("demo-data.csv", "first"),
  read_aphasia_demo("demo-data-repeats.csv", "repeat"),
  read_control_demo("demo-control-data.csv", "first"),
  read_control_demo("demo-control-data-repeats.csv", "repeat")) %>%
  mutate(Participant.ID = clean_id(Participant.ID)) %>%
  filter(!is.na(Participant.ID), Participant.ID != "") %>%
  distinct(Participant.ID, .keep_all = TRUE)

results <- read.csv("data/results-data.csv") %>%
  mutate(WAB = `WAB.........AQ.Note..for.Baycrest.and.NEURAL.corpora..WAB.scores.are.from.Bedside.WAB`) %>%
  select(Participant.ID, WAB) %>%
  mutate(control = FALSE, visit = "first")

results_repeats <- read.csv("data/results-data-repeats.csv") %>%
  mutate(WAB = `WAB.........AQ.Note..for.NEURAL.corpus..WAB.scores.are.from.Bedside.WAB`) %>%
  select(Participant.ID, WAB) %>%
  mutate(control = FALSE, visit = "repeats")

all_results <- bind_rows(results, results_repeats) %>%
  mutate(WAB = as.numeric(WAB), Participant.ID = clean_id(Participant.ID)) %>%
  filter(!is.na(Participant.ID), Participant.ID != "", !is.na(WAB)) %>%
  distinct(Participant.ID, .keep_all = TRUE)
#
#
#
# Transcript file names don't always match the Participant.ID in the spreadsheets.
# The corpus name in each .cha header tells us which prefix to add.
transcript_dir <- "pipeline/data/transcripts"

cha_files <- tibble(path = list.files(transcript_dir, pattern = "\\.cha$", full.names = TRUE)) %>%
  mutate(file = tools::file_path_sans_ext(basename(path)),
         id_line = map_chr(path, ~ str_subset(readLines(.x, warn = FALSE, encoding = "UTF-8"), "^@ID:.*\\|PAR\\|")[1]),
         corpus = str_split_i(str_remove(id_line, "^@ID:\\s*"), "\\|", 2)) %>%
  select(file, corpus)

other_files <- tibble(path = list.files(transcript_dir, pattern = "\\.(pdf|txt)$", full.names = TRUE)) %>%
  mutate(file = tools::file_path_sans_ext(basename(path)) %>% str_remove("-transcript$"),
         corpus = NA_character_) %>%
  filter(!file %in% cha_files$file) %>%
  select(file, corpus)

participant_key <- bind_rows(cha_files, other_files) %>%
  mutate(
    f = str_to_lower(file),
    c = str_to_lower(corpus),
    cand1 = case_when(
      c == "neural"        ~ paste0("neural", f),
      c == "neural-2"      ~ paste0("neural-2-", f),
      c == "fridriksson-2" ~ paste0("fridriksson-2-", f),
      c == "aprocsa" & str_detect(f, "^\\d") ~ paste0("aprocsa", f),
      str_detect(f, "^(mma|mba)") ~ paste0("umd-", f),
      TRUE ~ f),
    cand2 = case_when(
      c == "aprocsa" & str_detect(f, "^\\d") ~ paste0("aprocsa", str_remove(f, "_.*$")),
      TRUE ~ paste0(f, "a")),
    Participant.ID = case_when(
      cand1 %in% all_demographics$Participant.ID ~ cand1,
      cand2 %in% all_demographics$Participant.ID ~ cand2,
      TRUE ~ NA_character_)) %>%
  select(file, corpus, Participant.ID)
#
#
#
# Join a pipeline output to the participant info, drop speakers with dysarthria,
# and add the severity group
add_participant_info <- function(df) {
  df %>%
    inner_join(participant_key, by = "file") %>%
    inner_join(all_demographics, by = "Participant.ID") %>%
    left_join(all_results, by = "Participant.ID") %>%
    filter(is.na(Dysarthria) | str_trim(Dysarthria) != "Y") %>%
    mutate(group = case_when(
      control.x == TRUE & is.na(WAB) ~ "Control",
      WAB >= 93.8 ~ "Not Aphasic",
      WAB >= 0 & WAB <= 25 ~ "Very Severe Aphasia",
      WAB > 25 & WAB <= 50 ~ "Severe Aphasia",
      WAB > 50 & WAB <= 75 ~ "Moderate Aphasia",
      WAB > 75 & WAB < 93.8 ~ "Mild Aphasia") %>%
      factor(levels = c("Very Severe Aphasia", "Severe Aphasia", "Moderate Aphasia",
                        "Mild Aphasia", "Not Aphasic", "Control")))
}

transcription <- read.csv("pipeline/output/evaluation/transcript_metrics.csv") %>%
  add_participant_info() %>%
  filter(ref_words >= 10)   # too short to compare

keep <- transcription$file  # use the same recordings everywhere

concepts <- read.csv("pipeline/output/gpt/concept_coverage.csv") %>%
  add_participant_info() %>%
  filter(file %in% keep)

comprehension <- read.csv("pipeline/output/gpt/comprehension_comparison.csv") %>%
  add_participant_info() %>%
  mutate(whisper_cost_comp = accuracy_whisper_vs_key_covered - accuracy_human_vs_key_covered) %>%
  filter(file %in% keep)

summary <- read.csv("pipeline/output/gpt/summary_evaluation.csv") %>%
  add_participant_info() %>%
  filter(file %in% keep)
#
#
#
# Scatterplot of every metric against WAB, one panel per metric
metric_scatter <- function(df, metrics) {
  df %>%
    filter(!is.na(WAB), group != "Control") %>%
    pivot_longer(all_of(metrics), names_to = "metric", values_to = "value") %>%
    ggplot(aes(x = WAB, y = value, color = group)) +
    geom_point(alpha = 0.4) +
    geom_smooth(aes(group = 1), method = "loess", se = FALSE, color = "black") +
    geom_vline(xintercept = 93.8, linetype = "dashed", color = "grey50") +
    facet_wrap(~ metric, scales = "free_y") +
    labs(x = "WAB-AQ (higher = milder aphasia)", y = NULL, color = NULL) +
    theme_minimal()
}

# PCA on a set of metrics; plots the loadings on PC1 with the metric we chose highlighted
pc1_loadings <- function(df, metrics, chosen, title) {
  pca <- prcomp(df %>% select(all_of(metrics)) %>% drop_na(), scale = TRUE, center = TRUE)
  melt(pca$rotation) %>%
    filter(Var2 == "PC1") %>%
    ggplot(aes(x = Var1, y = value, fill = Var1 == chosen)) +
    geom_col() +
    scale_fill_manual(values = c(`TRUE` = "#B4532A", `FALSE` = "#B8C4D3"), guide = "none") +
    labs(y = "Loading on PC1", x = NULL, title = title) +
    theme_minimal() +
    coord_flip()
}

# LASSO with 10-fold CV; penalty chosen with the one-standard-error rule.
# Returns the predictors it kept (nonzero coefficients).
lasso_spec <- linear_reg() %>%
  set_mode("regression") %>%
  set_engine("glmnet") %>%
  set_args(mixture = 1, penalty = tune())

run_lasso <- function(df, outcome, predictors) {
  lasso_data <- df %>%
    filter(group != "Control", !is.na(WAB)) %>%
    select(all_of(c(outcome, predictors))) %>%
    mutate(across(where(is.character), str_trim)) %>%
    drop_na() %>%
    mutate(across(where(is.character), as.factor))
  cat("Recordings used:", nrow(lasso_data), "\n")

  lasso_recipe <- recipe(as.formula(paste(outcome, "~ .")), data = lasso_data) %>%
    step_nzv(all_predictors()) %>%
    step_dummy(all_nominal_predictors())
  lasso_wf <- workflow() %>% add_recipe(lasso_recipe) %>% add_model(lasso_spec)

  set.seed(253)
  lasso_models <- lasso_wf %>%
    tune_grid(grid = grid_regular(penalty(range = c(-5, -0.1)), levels = 50),
              resamples = vfold_cv(lasso_data, v = 10),
              metrics = metric_set(mae))

  best_penalty <- lasso_models %>% select_by_one_std_err(metric = "mae", desc(penalty))
  lasso_wf %>%
    finalize_workflow(parameters = best_penalty) %>%
    fit(data = lasso_data) %>%
    tidy() %>%
    filter(estimate != 0) %>%
    arrange(desc(abs(estimate)))
}

# Fit a linear model and check it: 10-fold CV MAE and R-squared (is it strong?),
# residual plots (is it wrong?), and the coefficients
lm_spec <- linear_reg() %>% set_mode("regression") %>% set_engine("lm")

evaluate_model <- function(model_recipe, data, y) {
  model_wf <- workflow() %>% add_recipe(model_recipe) %>% add_model(lm_spec)
  model_fit <- model_wf %>% fit(data = data)

  set.seed(253)
  model_cv <- model_wf %>%
    fit_resamples(resamples = vfold_cv(data, v = 10), metrics = metric_set(mae, rsq))
  print(model_cv %>% collect_metrics())

  resids <- model_fit %>%
    augment(new_data = data) %>%
    mutate(.resid = .data[[y]] - .pred)

  print(resids %>%
    ggplot(aes(x = .pred, y = .resid)) +
    geom_point(alpha = 0.3) +
    geom_smooth(se = FALSE) +
    geom_hline(yintercept = 0, color = "red") +
    labs(x = "Predicted", y = "Residual", title = paste(y, ": residuals vs. predicted")) +
    theme_classic())

  print(resids %>%
    ggplot(aes(x = WAB, y = .resid)) +
    geom_point(alpha = 0.3) +
    geom_smooth(se = FALSE) +
    geom_hline(yintercept = 0, color = "red") +
    labs(x = "WAB-AQ", y = "Residual", title = paste(y, ": residuals vs. WAB")) +
    theme_classic())

  print(model_fit %>% tidy())
  invisible(resids)
}

# Model data: drop the "other" and blank aphasia types, and missing values in the model columns
model_data <- function(df, cols) {
  df %>%
    filter(!Aphasia.Type %in% c("OPT", "OTH", "")) %>%
    drop_na(all_of(cols))
}

# Mean of a metric by severity group and apraxia. Bar positions are worked out by hand
# so single bars (like Control) sit centered on their label.
apraxia_bars <- function(df, y) {
  df %>%
    filter(!is.na(group)) %>%
    mutate(apraxia = case_when(
      group == "Control" ~ "Control",
      str_trim(Apraxia.of.Speech) == "Y" ~ "Apraxia",
      str_trim(Apraxia.of.Speech) == "N" ~ "No apraxia",
      TRUE ~ NA_character_)) %>%
    filter(!is.na(apraxia)) %>%
    group_by(group, apraxia) %>%
    summarise(mean = mean({{ y }}, na.rm = TRUE), n = n(), .groups = "drop") %>%
    filter(n >= 5) %>%   # hide groups with fewer than 5 recordings
    mutate(group = droplevels(group),
           apraxia = factor(apraxia, levels = c("No apraxia", "Apraxia", "Control"))) %>%
    arrange(group, apraxia) %>%
    group_by(group) %>%
    mutate(k = n(), i = row_number(),
           xpos = as.numeric(group) + (i - (k + 1) / 2) * 0.38) %>%
    ungroup()
}

plot_apraxia_bars <- function(bars, y_label, title) {
  ggplot(bars, aes(x = xpos, y = mean, fill = apraxia)) +
    geom_col(width = 0.36) +
    geom_text(aes(label = round(mean, 2)), vjust = -0.4, size = 3.5) +
    scale_fill_manual(values = c("Apraxia" = "#F2A57E", "No apraxia" = "#1E2A3A", "Control" = "#B8C4D3")) +
    scale_x_continuous(breaks = seq_along(levels(bars$group)),
                       labels = str_remove(levels(bars$group), " Aphasia")) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    labs(x = NULL, y = y_label, fill = NULL, title = title) +
    theme_minimal() +
    theme(legend.position = "top", panel.grid.major.x = element_blank())
}

transcript_colors <- c("Human transcript" = "#5B7BA3", "Whisper transcript" = "#B4532A")
#
#
#
#
#
#
#
#
#
#
#
transcription %>%
  apraxia_bars(lcs_f1) %>%
  plot_apraxia_bars("Whisper accuracy (LCS_F1)", "")
```
#
#
#
#
#
#
#
#
concepts %>%
  apraxia_bars(concept_recall) %>%
  plot_apraxia_bars("Concept similarity (concept recall)", "")
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
comprehension %>%
  filter(!is.na(group), n_covered >= 3) %>%
  group_by(group) %>%
  summarise(`Human transcript`   = mean(accuracy_human_vs_key_covered, na.rm = TRUE),
            `Whisper transcript` = mean(accuracy_whisper_vs_key_covered, na.rm = TRUE)) %>%
  pivot_longer(-group, names_to = "source", values_to = "accuracy") %>%
  ggplot(aes(x = group, y = accuracy, fill = source)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  geom_text(aes(label = round(accuracy, 2)), position = position_dodge(width = 0.8), vjust = -0.4, size = 3.5) +
  scale_fill_manual(values = transcript_colors) +
  scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
  scale_x_discrete(labels = function(x) str_remove(x, " Aphasia")) +
  labs(x = NULL, y = "Answer accuracy", fill = NULL, title = "") +
  theme_minimal() +
  theme(legend.position = "top", panel.grid.major.x = element_blank())
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
