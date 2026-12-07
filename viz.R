# run `Rscript visualizations.R` in the terminal to generate charts!!
# charts will output in the folder --> charts_r/ 

library(tidyverse)

# create the output folder for R charts
dir.create("charts_r", showWarnings = FALSE)

# helper to convert decimal or 0-1 proportions into 0-100 percentages
to_pct <- function(x) {
  vals <- as.numeric(str_remove(as.character(x), "%")) # nolint
  if (max(vals, na.rm = TRUE) <= 1.0) {
    vals <- vals * 100
  }
  vals
}

# clean slide theme
theme_slides <- theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", size = 16, margin = margin(b = 10)), # nolint
    panel.grid.minor = element_blank(),
    legend.position = "right"
  )

# ---------------------------------------------------------
# CHART 1: Human vs. Whisper Main Concept Scores (Scatterplot)
# ---------------------------------------------------------
cc <- read_csv("gpt/concept_coverage.csv", show_col_types = FALSE) |>
  mutate(Cohort = coalesce(str_extract(file, "^[A-Za-z]+"), "Grant/Num"))

max_val <- max(c(cc$mc_score_human, cc$mc_score_whisper), na.rm = TRUE) + 5

p1 <- ggplot(cc, aes(x = mc_score_human, y = mc_score_whisper, color = Cohort)) + # nolint
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray40", linewidth = 0.8) + # nolint
  geom_point(size = 3.2, alpha = 0.85) +
  coord_cartesian(xlim = c(0, max_val), ylim = c(0, max_val)) +
  labs(
    title = "Main Concept Coverage: Human vs. Whisper (N = 63)",
    subtitle = "Dashed line indicates when Human = Whisper",
    x = "Human Transcript MC Score (max 102)",
    y = "Whisper Transcript MC Score (max 102)"
  ) +
  theme_slides

ggsave("charts_r/1_mc_human_vs_whisper.png",
       p1, width = 8, height = 6, dpi = 300, bg = "white")

# ---------------------------------------------------------
# CHART 2: Comprehension Accuracy by Question Type (Grouped Barchart plot)
# ---------------------------------------------------------
qtype <- read_csv("gpt/comprehension_by_type.csv", show_col_types = FALSE) |>
  mutate(
    Human = to_pct(accuracy_human_vs_key),
    Whisper = to_pct(accuracy_whisper_vs_key),
    type = factor(type, levels = c("SMI", "SD", "IMI", "ID"))
  ) |>
  pivot_longer(cols = c(Human, Whisper), names_to = "Transcript", values_to = "Accuracy") # nolint

p2 <- ggplot(qtype, aes(x = type, y = Accuracy, fill = Transcript)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.68) +
  geom_text(
    aes(label = paste0(round(Accuracy), "%")),
    position = position_dodge(width = 0.75),
    vjust = -0.5,
    size = 4.2,
    fontface = "bold"
  ) +
  scale_fill_manual(values = c("Human" = "#2b5c8f", "Whisper" = "#e07a5f")) +
  ylim(0, 100) +
  labs(
    title = "Comprehension Accuracy by Question Type",
    x = "Question Category",
    y = "Mean Accuracy (%)"
  ) +
  theme_slides

ggsave("charts_r/2_comprehension_by_type.png",
       p2, width = 8, height = 5.5, dpi = 300, bg = "white")

# ---------------------------------------------------------
# CHART 3: Summary of Faithfulness & Concept Recall (Boxplot)
# ---------------------------------------------------------
se <- read_csv("gpt/summary_evaluation.csv", show_col_types = FALSE) |>
  transmute(
    `Faithfulness\n(Human)` = to_pct(faithfulness_human),
    `Faithfulness\n(Whisper)` = to_pct(faithfulness_whisper),
    `Concept Recall\n(Human)` = to_pct(concept_recall_human),
    `Concept Recall\n(Whisper)` = to_pct(concept_recall_whisper)
  ) |>
  pivot_longer(everything(), names_to = "Metric", values_to = "Score") |>
  mutate(
    Transcript = if_else(str_detect(Metric, "Human"), "Human", "Whisper"),
    Metric = factor(Metric, levels = c(
      "Faithfulness\n(Human)", "Faithfulness\n(Whisper)",
      "Concept Recall\n(Human)", "Concept Recall\n(Whisper)"
    ))
  )

p3 <- ggplot(se, aes(x = Metric, y = Score, fill = Transcript)) +
  geom_boxplot(width = 0.45, alpha = 0.9, outlier.size = 2.2) +
  scale_fill_manual(values = c("Human" = "#2b5c8f", "Whisper" = "#e07a5f")) +
  ylim(0, 105) +
  labs(
    title = "Summary Faithfulness & Concept Recall Distributions",
    x = NULL,
    y = "Score (%)"
  ) +
  theme_slides

ggsave("charts_r/3_summary_eval_boxplots.png",
       p3, width = 8.5, height = 5.5, dpi = 300, bg = "white")

# ---------------------------------------------------------
# CHART 4: Transcript Similarity (LCS F1) vs. MC Retention
# ---------------------------------------------------------
tm <- read_csv("evaluation/transcript_metrics.csv", show_col_types = FALSE) |>
  mutate(LCS_F1 = to_pct(lcs_f1))

merged <- inner_join(cc, tm, by = "file")

p4 <- ggplot(merged, aes(x = LCS_F1, y = mc_score_whisper)) +
  geom_smooth(method = "lm", color = "#e07a5f", fill = "#e07a5f", alpha = 0.2) +
  geom_point(color = "#2b5c8f", size = 3, alpha = 0.8) +
  coord_cartesian(ylim = c(0, 90)) +
  labs(
    title = "Does ASR Similarity Predict Clinical Content Capture?",
    x = "Transcript Similarity to Human (LCS F1 %)",
    y = "Whisper Main Concept Score (max 102)"
  ) +
  theme_slides

ggsave("charts_r/4_asr_similarity_vs_mc.png",
       p4, width = 8, height = 5.5, dpi = 300, bg = "white")

message("Generated! Saved the 4 ggplot2 charts to charts_r/")