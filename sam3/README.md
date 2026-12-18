# SAM3 tracking configuration

These options control how SAM3 finds objects, follows them between frames, and
cleans up their output masks. This document describes the values currently set
in `sam3/model_builder.py`; those values are not necessarily the model's
built-in defaults. There really isn't a good easily accessible source of this information that I am aware of. Everything has been trial and error for the most part. 

### A note about model-versus-pipeline settings

The first reference table contains pipeline controls that are reasonable to tune
for a particular video, such as score thresholds, cleanup, and reconditioning.
Most options in this architecture section were chosen together when the model
was trained. If a pretrained checkpoint is used, changing the booleans or
dimensions here may either require matching weights or alter behavior in ways
the checkpoint was not trained to support. If you are curious you should absolutly mess with all the things though.

However, I have placed a few safeguards which should help in some cases. Also, the architecture has changed more than a little since I've been working on this as you may have noticed changes to the rope implimention and attention mechanisms. I found some janky shit pulled by Meta in the later, which I removed, and only applies to those of you trying to use FA3. Lastly, sam3 and sam3.1 in native forms are not trainable by us who don't have giant 80gb clusters and for sure not with lora/peft so don't bother with transformers. Converting sam weights directly to bfloat16 or fp16 causes severe numerical instability and mask artifacts.. My guess is because the encoder compounds any error 3x but I don't have the means to test that theory.  Injecting low rank adapters into a few linear layers without properly training the presence head, bipartite matching losses, or negative samples breaks detection or causes catastrophic collapse. most uploads on the HuggingFace are failed runs or quantization conversions.  Transformers integration for sam lacks loss computation.. so peft/lora workflows either fail or produce junk weights.  If you find tuned version be suspect. 

The pipeline script selects for probabilities that are suitable for this project's needs and detection of 1 object (the object in the middle of the frame) is default so setting low detection thresholds is ideal since it will only pick 1 in the end anyway. If set higher it might not find anything then you will throw a bucket error. Better it throws the error then produce a video with no mask. If there are more than 1 person in your video change max_num_objects and num_obj_for_compile to however many people you want to track. This will apply to sam3 and sam3.1 video and image. Sam3 considers left and right eye versions of your object as the same object and will track both if you use the right text prompt however you will still need to set max_num_objects=2 num_obj_for_compile=2. Both now default to 2 in sbs mode with overrides now added to ui. sbs mode sends the entire sbs frame to sam and matanyone without separating/creating a left and right eye frame first, which works well. The second sbs mode sends the entire frame to sam and then splits the frame for matanyone2. Matanyone2 is the bottleneck in this script it's kind of a crap model.

Overhauled the decoder. This sam3.1 is now a few tokens short of a full stack.


## Terms

- **Detection:** A proposed object found in one frame, usually consisting of a
  box, a mask, and a confidence score.
- **Track or masklet:** The same object followed across multiple frames.
- **Overlap:** The amount by which two masks occupy the same pixels. SAM3
  commonly measures this as **IoU**: shared area divided by combined area. An
  IoU of `1` means identical masks; `0` means no overlap.
- **NMS (non-maximum suppression):** A cleanup step used when the model finds
  several detections for the same object. It keeps the strongest detection and
  removes weaker detections that overlap it too much.
- **Reconditioning:** Giving an existing track a fresh, current mask as a new
  tracking reference so that small errors do not accumulate.
- **Grounding:** Matching a text, box, or other user prompt to objects in a
  frame.

## Current values

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `score_threshold_detection` | `25` | Sets the confidence score a detection must exceed. Scores are converted to probabilities from `0` to `1`, where higher means more confident. A threshold of `25` is impossible to reach, so this setting effectively filters out every detection at this stage. |
| `det_nms_thresh` | `0` | Controls duplicate removal, or NMS. Imagine the model draws three overlapping boxes around the same person: NMS keeps the most confident box and removes the others. This value is the overlap at which a weaker box is considered a duplicate. NMS is enabled only above `0`, so `0` disables it. |
| `det_nms_use_iom` | `False` | Chooses the overlap formula used by duplicate removal. `False` uses IoU, which divides shared area by the two masks' combined area. `True` would use IoM, which divides shared area by the smaller mask's area and is more sensitive to a small mask inside a larger one. This has no effect while duplicate removal is disabled. |
| `assoc_iou_thresh` | `0` | Sets how much a new detection must overlap an existing tracked mask before SAM3 treats it as the same object. At `0`, the "at least this much overlap" test also succeeds for zero overlap. Once a track exists, this can associate an unrelated detection with it instead of starting a new track. |
| `new_det_thresh` | `0` | Sets the minimum confidence required to start a brand-new track. At `0`, confidence itself does not prevent a kept detection from becoming a track. The detection must still pass the earlier detection filters. |
| `hotstart_delay` | `0` | Lets SAM3 watch the first few frames of a new track before showing or trusting it. For example, a value of `5` can hold back a questionable new object until five frames of evidence exist. `0` means no delay: output is immediate and the hot-start checks are disabled. |
| `hotstart_unmatch_thresh` | `0` | During the hot-start period, this is the number of consecutive frames in which a new object may go unmatched before SAM3 removes it. It is not used because `hotstart_delay=0`. |
| `hotstart_dup_thresh` | `0` | During hot-start, this is the number of overlap events that can mark two new tracks as duplicates. SAM3 can then remove the later or duplicate track. It is not used because `hotstart_delay=0`. |
| `suppress_unmatched_only_within_hotstart` | `False` | Decides when a missing object can be hidden from the output. `True` would hide unmatched tracks only while they are newly starting. `False` also allows an established track to be hidden when its keep-alive score reaches zero or below. |
| `suppress_overlapping_based_on_recent_occlusion_threshold` | `0.0` | Handles two tracks overlapping because one object was hidden and later reappeared. A positive value tells SAM3 to compare their masks; if the overlap reaches that value and the visibility history identifies a preferred track, it can hide the other one. `0.0` disables the feature. |
| `suppress_det_close_to_boundary` | `False` | When enabled, rejects detections whose box center is within 2.5% of an image edge. This can discard partially visible objects entering from outside the frame. `False` keeps those edge detections. |
| `fill_hole_area` | `16` | Fills small empty gaps inside an object mask. The value is measured in mask pixels: `16` fills a connected hole containing up to 16 pixels, but leaves larger holes unchanged. |
| `recondition_every_nth_frame` | `32` | Refreshes an established track every 32 frames when a matching current detection is available. This periodically gives SAM3 a fresh, accurate reference and helps prevent tracking drift. A value of `0` or less would disable periodic refreshing. |
| `use_iom_recondition` | `False` | Chooses how overlap is calculated when deciding whether a detection is a safe reference for refreshing a track. `False` uses IoU. `True` uses IoM, which is more sensitive to a small object contained inside another mask. |
| `iom_thresh_recondition` | `0` | Sets the minimum IoM overlap needed to refresh a track when `use_iom_recondition=True`. A useful threshold would prevent refreshing from a weak match. It is currently ignored because IoM mode is off. |
| `masklet_confirmation_enable` | `False` | Adds an extra reliability stage: a new track may need to be detected across several frames before SAM3 marks it as confirmed. This can reduce one-frame false positives but delays trust in real new objects. `False` disables this confirmation stage. |
| `reconstruction_bbox_iou_thresh` | `-1` | Detects a track that may have drifted away from its intended object by comparing the box around the tracked mask with the box of a confident detection. If their overlap falls below a positive threshold, SAM3 can refresh the track. `-1` disables this check. |
| `reconstruction_bbox_det_score` | `0` | Sets the minimum confidence a detection needs before it can trigger the drift correction above. At `0`, confidence would not block an otherwise eligible detection. It has no practical effect while the drift check is disabled. |
| `postprocess_batch_size` | `1` | Controls how many frames are grouped for final mask cleanup and formatting. `1` handles each frame immediately. A larger number can improve processing speed but makes SAM3 wait for a full group of frames. |
| `use_batched_grounding` | `False` | Chooses whether prompt-to-object matching is handled as a batch or through the ordinary per-frame path. Batching can improve hardware efficiency but is more complex. `False` selects the ordinary path. |
| `batched_grounding_batch_size` | `0` | Sets how many grounding items are processed together if batched grounding is enabled. A positive size is required for that path to be useful. The value is unused while `use_batched_grounding=False`. |
| `max_num_kboxes` | `0` | Limits how many box prompts are included in a startup warm-up test. Warm-up runs examples in advance so later model execution is faster. `0` skips this box-prompt warm-up loop. |
| `sprinkle_removal_area` | `8` | Intended to remove tiny isolated foreground blobs, or "sprinkles," from a mask. A component of only a few pixels is often noise rather than part of the object. The cleanup helper currently accepts this setting but calculates the actual cutoff from `fill_hole_area`, so `8` has no independent effect. |
| `is_multiplex` | `True` | Enables the multi-object implementation, which groups several object tracks so their shared detector and tracker computations can run together. `True` selects that optimized path. The flag must have the same value on the tracker, detector, and combined model. |

## `Sam3VideoTrackingMultiplexDemo` architecture settings

These settings come from the lower-level tracker constructed in
`sam3/model_builder.py`. Many are part of the trained model design. Changing
them can be incompatible with the checkpoint, so they should normally be left
as configured. The rows below explain the purpose of each setting even when it
is not a recommended tuning control.

### Core components and image processing

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `backbone` | `backbone` | The vision network that converts each video image into a compact description of its visual features. It is the part that recognizes shapes, colors, textures, and other image content. |
| `transformer` | `transformer` | The attention-based module that combines the current image with information saved from earlier frames. |
| `maskmem_backbone` | `maskmem_backbone` | The memory encoder that turns a current mask and image features into a compact memory that can be used on later frames. |
| `multiplex_controller` | `multiplex_controller` | Manages packing multiple object tracks into shared batches. It decides how padded slots and active objects are grouped for efficient processing. |
| `image_size` | `1008` | The square processing resolution used internally. Input frames are resized to `1008 x 1008` for the model, even if the original video has another size. |
| `backbone_stride` | `14` | The amount by which the vision backbone reduces image resolution. A stride of `14` means spatial features are roughly 14 pixels apart in the original `1008`-pixel input. |
| `num_maskmem` | `7` | The number of mask-memory slots available to the tracker. In this setup, that represents the initial/current reference plus up to six previous-frame memories. |
| `use_high_res_features_in_sam` | `True` | Gives the final mask decoder finer, higher-resolution feature maps. This generally helps preserve small details and sharp object edges, at some computation cost. |

### Temporal object memory

An **object pointer** is a compact numeric summary of an object's appearance and
identity. It is different from a pixel mask: a mask says exactly which pixels
belong to the object, while a pointer is a short feature vector used by the
attention model.

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `use_obj_ptrs_in_encoder` | `True` | Lets the attention encoder use object summaries from other frames. This helps the current frame's prediction remember which object it is following. |
| `max_obj_ptrs_in_encoder` | `16` | The maximum number of historical object summaries the encoder can consider at once. This bounds memory and compute use while retaining recent temporal context. |
| `add_tpos_enc_to_obj_ptrs` | `True` | Adds a representation of how old each object summary is. This lets the model distinguish a pointer from one frame ago from one from many frames ago. |
| `proj_tpos_enc_in_obj_ptrs` | `True` | Processes the object age information with an additional projection layer to keep temporal and spatial information from interfering with one another. |
| `use_mlp_for_obj_ptr_proj` | `True` | Uses a small multi-layer network, rather than a single linear layer, to turn mask-decoder output into an object pointer. This allows a richer transformation. |
| `sincos_tpos_enc` | `True` | Encodes time positions with sine and cosine patterns. These patterns represent order and distance without requiring a separate learned value for every frame number. |
| `use_maskmem_tpos_v2` | `True` | Uses the newer layout for time-position codes in the memory bank, where conditioning-frame identity is handled separately from ordinary frame age. |

### Object-presence and missing-object handling

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `pred_obj_scores` | `True` | Asks the mask decoder to predict whether the object is actually present in the frame, in addition to predicting its mask. |
| `pred_obj_scores_mlp` | `True` | Uses a small multi-layer network to make that object-presence prediction, rather than a simpler single layer. |
| `fixed_no_obj_ptr` | `True` | When the fixed-pointer path is used, an absent object contributes no normal object pointer, preventing the missing mask from leaving a misleading identity signal. This setting requires object scores and object pointers. In this configuration, `use_linear_no_obj_ptr=True` selects the learned linear no-object transformation instead, so this flag is not the branch currently controlling the absent-object representation. |
| `use_no_obj_ptr` | `True` | Enables a special representation for "the target is not present." Without it, the model could treat an absent object like a normal, uncertain object. |
| `use_linear_no_obj_ptr` | `True` | Produces the "no object" pointer by transforming the current pointer through a linear layer. This is more dynamic than using a fixed learned token for every absent object. |
| `no_obj_embed_spatial` | `True` | Also places a "no object" embedding into spatial feature processing, so the absence state can affect mask and memory features, not just object-pointer attention. |
| `directly_add_no_mem_embed` | `True` | On a frame with no previous memory, adds a learned "no memory yet" token directly to the image feature instead of running the full memory transformer. This is mainly used for starting/reference frames. |

### Mask generation and candidate selection

When segmentation is ambiguous, the decoder may produce several candidate masks
for one prompt. A later step chooses one using predicted quality and stability.

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `multimask_output_in_sam` | `True` | Allows the SAM mask decoder to generate multiple candidate masks for an ambiguous point or box prompt instead of only one. |
| `multimask_output_for_tracking` | `True` | Extends the multiple-candidate behavior to propagation frames, where SAM is predicting the tracked object from temporal memory. |
| `multimask_min_pt_num` | `0` | The minimum point count at which multiple candidate masks may be generated. With `0`, this behavior can apply even before a conventional point prompt is present. |
| `multimask_max_pt_num` | `1` | The maximum point count for multiple candidates. A box counts as two points, so after one point or with denser prompting, the model switches to the other output mode. |
| `num_multimask_outputs` | `3` | Generates three candidate masks when multiple-mask mode is active. The model chooses the best candidate for later tracking. |
| `use_multimask_token_for_obj_ptr` | `True` | Builds the temporal object pointer from the token associated with the selected candidate mask, rather than always using a single shared mask token. |
| `sam_mask_decoder_extra_args.dynamic_multimask_via_stability` | `True` | Enables a fallback candidate-selection rule based on mask stability during evaluation. Stability measures whether a candidate changes substantially around its threshold. |
| `sam_mask_decoder_extra_args.dynamic_multimask_stability_delta` | `0.05` | Tests candidate stability by perturbing the mask threshold by 0.05. A mask is stable when this small change does not radically alter its shape. |
| `sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh` | `0.98` | Requires at least 98% agreement between nearby thresholded versions before a mask is considered stable. High values favor conservative, well-defined boundaries. |

### Masks stored as tracking memory

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `apply_sigmoid_to_mask_logits_for_mem_enc` | `True` | Converts raw mask values from an unlimited numeric range into values between `0` and `1` before storing them in memory. This is required by the recent multi-object implementation. |
| `sigmoid_scale_for_mem_enc` | `2.0` | Multiplies the converted mask probabilities by `2` before memory encoding. This makes the stored object evidence stronger. |
| `sigmoid_bias_for_mem_enc` | `-1.0` | Subtracts `1` after scaling. Together with the scale of `2`, foreground probabilities near `1` become roughly `+1` and background probabilities near `0` become roughly `-1`. |
| `non_overlap_masks_for_mem_enc` | `False` | Would force multiple object masks to compete for each pixel before they are written to memory. `False` allows masks to retain overlap in the stored memory representation. |
| `add_output_suppression_embeddings` | `True` | Marks active and inactive multiplex slots with learned values, telling the mask decoder which padded object slots should not produce real output. |
| `add_object_conditional_embeddings` | `False` | Would add a separate learned identity to distinguish objects supplied as initial prompts from automatically propagated objects. It is disabled here. |
| `condition_as_mask_input` | `True` | Instead of using the separate embedding above, adds a condition/status channel to the mask sent into the memory encoder so it knows which objects were directly prompted. |
| `condition_as_mask_input_fg` | `1.0` | The value placed in that extra condition channel for a directly conditioned object. |
| `condition_as_mask_input_bg` | `0.0` | The value placed in that extra condition channel for an automatically propagated object. |

### Direct prompts, conditioning, and evaluation

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `use_mask_input_as_output_without_sam` | `True` | When the user supplies a mask prompt, uses that mask directly as the known output instead of asking the SAM decoder to recreate it. The model can still derive an object pointer from it for future tracking. |
| `save_image_features` | `True` | Retains processed image features needed for later interaction or reuse, instead of discarding them after a frame is initially processed. |
| `iou_prediction_use_sigmoid` | `False` | Leaves predicted mask-quality (IoU) values in their raw model range rather than squeezing them through a sigmoid into `[0, 1]`. Candidate ordering still works through their relative values. |
| `forward_backbone_per_frame_for_eval` | `True` | Processes the image feature extractor one video frame at a time during evaluation. This reduces peak GPU memory on long videos; processing all frames together can be faster but uses much more memory. |
| `offload_output_to_cpu_for_eval` | `False` | Keeps generated evaluation outputs on the current accelerator instead of moving them to CPU memory. This is faster, but uses more GPU memory. |
| `trim_past_non_cond_mem_for_eval` | `False` | Does not discard old, no-longer-needed propagated frame outputs from the evaluation state. Enabling it can save CPU/GPU memory for very long videos, but discards data that may be needed for later inspection. |
| `max_cond_frames_in_attn` | `4` | Limits each current prediction to at most four directly prompted/conditioning frames in attention. This provides a few strong references while keeping memory and computation bounded. |
| `is_dynamic_model` | `True` | Enables the dynamic demo behavior, including interaction and object-state changes after tracking has begun rather than treating the model as a fixed, one-pass static pipeline. |
| `apply_temporal_disambiguation` | `True` by argument | Enables the tracking layer's logic for resolving ambiguous object identities over time. The builder receives the actual boolean from the caller. |
| `video_loader_type` | `video_loader_type` | Selects the video decoder, commonly `torchcodec` or `cv2`. `torchcodec` is designed for torch-native video loading; OpenCV is often a more widely available fallback. |

### Runtime and test reproducibility

| Option | Value | Plain-language description |
| --- | ---: | --- |
| `randomness_fix` | `True` | Separates a fixed-seed secondary random-number generator from the main generator. In multi-GPU or uneven workloads, this keeps random control flow from moving the shared RNG out of sync. |
| `compile_all_components` | `compile` | When the builder's `compile` flag is true, asks PyTorch to compile model components for optimized execution. Startup/warm-up takes longer, but steady-state tracking can be faster. |
| `use_memory_selection` | `False` | Disables an optional filter that scores and selects which memory frames appear useful. With it off, the configured recent/conditioning memory strategy is used directly. |
| `max_num_objects` | `max_num_objects` | The caller-controlled ceiling on active tracked objects. For this pipeline, use `1` when the video intentionally contains only one target. |
| `num_obj_for_compile` | `num_obj_for_compile` | The representative object count used to build compiled execution shapes. It affects compilation and static-shape caching, not necessarily the absolute runtime object limit. |


