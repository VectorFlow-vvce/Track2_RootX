IOU_SECTION_HTML = """
<div class="info-card">
  <div style="font-size:1rem;font-weight:800;color:#ffffff;margin-bottom:0.6rem;">What IoU Means</div>
  <div style="color:#ffffff;line-height:1.8;">
    IoU, or Intersection over Union, measures how much the predicted mask overlaps the ground-truth mask.
    A higher score means the prediction is closer to the true segmentation.
  </div>
  <div style="margin-top:0.9rem;color:#ffffff;line-height:1.8;">
    <b>Formula:</b> IoU = Intersection / Union
  </div>
  <div style="margin-top:0.9rem;color:#ffffff;line-height:1.8;">
    <b>How we calculate it:</b>
    <ol style="margin-top:0.4rem;padding-left:1.3rem;">
      <li>Convert both masks to class IDs.</li>
      <li>Match the prediction and ground-truth sizes if needed.</li>
      <li>Compute overlap for each class.</li>
      <li>Average the valid class IoUs to get the mean IoU score.</li>
    </ol>
  </div>
</div>
"""

IOU_CODE_SNIPPET = """def calculate_iou(pred_mask, true_mask, num_classes=10):
    pred_ids = mask_to_class_ids(pred_mask)
    true_ids = mask_to_class_ids(true_mask)

    if pred_ids.shape != true_ids.shape:
        true_ids = resize_mask_nearest(true_ids, pred_ids.shape[::-1])

    ious = []
    for class_id in range(num_classes):
        pred_class = pred_ids == class_id
        true_class = true_ids == class_id
        union = np.logical_or(pred_class, true_class).sum()
        if union == 0:
            continue
        intersection = np.logical_and(pred_class, true_class).sum()
        ious.append(intersection / union)

    return 1.0 if not ious else float(np.mean(ious))"""
