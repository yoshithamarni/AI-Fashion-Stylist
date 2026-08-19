import streamlit as st
import numpy as np
from PIL import Image
import mediapipe as mp


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Fashion Stylist",
    page_icon="👗",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("👗 AI Fashion Stylist")

st.write(
    "Get personalized fashion recommendations based on "
    "your appearance and body proportion."
)


# ============================================================
# SESSION STATE
# ============================================================

if "body_result" not in st.session_state:
    st.session_state.body_result = None

if "photo_result" not in st.session_state:
    st.session_state.photo_result = None


# ============================================================
# BASIC DISTANCE FUNCTION
# ============================================================

def distance(p1, p2):

    return float(
        np.sqrt(
            (p1.x - p2.x) ** 2 +
            (p1.y - p2.y) ** 2
        )
    )


# ============================================================
# RESIZE IMAGE
# ============================================================

def prepare_image(image, max_size=1000):

    image = image.convert("RGB")

    width, height = image.size

    largest_side = max(width, height)

    if largest_side > max_size:

        scale = max_size / largest_side

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

    return image


# ============================================================
# BODY ANALYSIS
# ============================================================

def analyze_body(image):

    try:

        image = prepare_image(image)

        image_rgb = np.array(image)

        # ----------------------------------------------------
        # Create MediaPipe only when analysis is requested
        # ----------------------------------------------------

        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:

            result = pose.process(image_rgb)


        # ----------------------------------------------------
        # No person
        # ----------------------------------------------------

        if result.pose_landmarks is None:

            return {
                "success": False,
                "message": "No person detected."
            }


        landmarks = result.pose_landmarks.landmark

        P = mp.solutions.pose.PoseLandmark


        # ----------------------------------------------------
        # Required landmarks
        # ----------------------------------------------------

        left_shoulder = landmarks[P.LEFT_SHOULDER]
        right_shoulder = landmarks[P.RIGHT_SHOULDER]

        left_hip = landmarks[P.LEFT_HIP]
        right_hip = landmarks[P.RIGHT_HIP]

        left_knee = landmarks[P.LEFT_KNEE]
        right_knee = landmarks[P.RIGHT_KNEE]

        left_ankle = landmarks[P.LEFT_ANKLE]
        right_ankle = landmarks[P.RIGHT_ANKLE]


        # ----------------------------------------------------
        # Visibility
        # ----------------------------------------------------

        points = [
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip,
            left_knee,
            right_knee,
            left_ankle,
            right_ankle
        ]


        visible_points = 0

        for point in points:

            if point.visibility >= 0.35:
                visible_points += 1


        if visible_points < 6:

            return {
                "success": False,
                "message": (
                    "The complete body could not be detected. "
                    "Please take a clearer full-body photo."
                )
            }


        # ----------------------------------------------------
        # Shoulder width
        # ----------------------------------------------------

        shoulder_width = distance(
            left_shoulder,
            right_shoulder
        )


        # ----------------------------------------------------
        # Hip width
        # ----------------------------------------------------

        hip_width = distance(
            left_hip,
            right_hip
        )


        if hip_width <= 0:

            return {
                "success": False,
                "message": "Hip landmarks could not be measured."
            }


        # ----------------------------------------------------
        # Shoulder / hip ratio
        # ----------------------------------------------------

        shoulder_hip_ratio = (
            shoulder_width / hip_width
        )


        # ----------------------------------------------------
        # Torso length
        # ----------------------------------------------------

        shoulder_y = (
            left_shoulder.y +
            right_shoulder.y
        ) / 2


        hip_y = (
            left_hip.y +
            right_hip.y
        ) / 2


        torso_length = abs(
            hip_y - shoulder_y
        )


        # ----------------------------------------------------
        # Leg length
        # ----------------------------------------------------

        left_leg = (
            distance(
                left_hip,
                left_knee
            )
            +
            distance(
                left_knee,
                left_ankle
            )
        )


        right_leg = (
            distance(
                right_hip,
                right_knee
            )
            +
            distance(
                right_knee,
                right_ankle
            )
        )


        leg_length = (
            left_leg +
            right_leg
        ) / 2


        # ----------------------------------------------------
        # Torso / leg ratio
        # ----------------------------------------------------

        if leg_length > 0:

            torso_leg_ratio = (
                torso_length /
                leg_length
            )

        else:

            torso_leg_ratio = 0


        # ====================================================
        # BODY PROPORTION CLASSIFICATION
        # ====================================================

        if shoulder_hip_ratio >= 1.15:

            body_shape = "Inverted Triangle"


        elif shoulder_hip_ratio <= 0.87:

            body_shape = "Pear / Triangle"


        elif torso_leg_ratio >= 0.52:

            body_shape = "Rectangle / Straight"


        else:

            body_shape = "Balanced"


        # ====================================================
        # RETURN
        # ====================================================

        return {

            "success": True,

            "shape": body_shape,

            "shoulder_width": round(
                shoulder_width,
                3
            ),

            "hip_width": round(
                hip_width,
                3
            ),

            "shoulder_hip_ratio": round(
                shoulder_hip_ratio,
                2
            ),

            "torso_leg_ratio": round(
                torso_leg_ratio,
                2
            )
        }


    except Exception as e:

        return {
            "success": False,
            "message": str(e)
        }


# ============================================================
# MANUAL BODY ANALYSIS
# ============================================================

def manual_analysis(
    shoulder,
    waist,
    hip,
    height
):

    if (
        shoulder <= 0
        or waist <= 0
        or hip <= 0
        or height <= 0
    ):

        return None


    shoulder_hip_ratio = (
        shoulder / hip
    )


    waist_hip_ratio = (
        waist / hip
    )


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    if (
        shoulder_hip_ratio >= 1.15
        and waist_hip_ratio > 0.75
    ):

        shape = "Inverted Triangle"


    elif (
        shoulder_hip_ratio <= 0.87
        and waist_hip_ratio > 0.75
    ):

        shape = "Pear / Triangle"


    elif waist_hip_ratio <= 0.75:

        shape = "Hourglass"


    else:

        shape = "Rectangle / Straight"


    return {

        "success": True,

        "shape": shape,

        "shoulder": shoulder,

        "waist": waist,

        "hip": hip,

        "height": height,

        "shoulder_hip_ratio": round(
            shoulder_hip_ratio,
            2
        ),

        "waist_hip_ratio": round(
            waist_hip_ratio,
            2
        )
    }


# ============================================================
# APPEARANCE INPUT
# ============================================================

st.header("👤 Your Appearance")


col1, col2 = st.columns(2)


with col1:

    hair_color = st.selectbox(
        "💇 Hair Color",
        [
            "Black",
            "Dark Brown",
            "Brown",
            "Light Brown",
            "Blonde",
            "Red",
            "Grey",
            "Other"
        ]
    )


with col2:

    eye_color = st.selectbox(
        "👁️ Eye Color",
        [
            "Black",
            "Dark Brown",
            "Brown",
            "Hazel",
            "Green",
            "Blue",
            "Grey",
            "Other"
        ]
    )


col3, col4 = st.columns(2)


with col3:

    skin_tone = st.selectbox(
        "🎨 Skin Tone",
        [
            "Very Fair",
            "Fair",
            "Light",
            "Medium",
            "Tan",
            "Deep"
        ]
    )


with col4:

    undertone = st.selectbox(
        "✨ Undertone",
        [
            "Warm",
            "Cool",
            "Neutral"
        ]
    )


# ============================================================
# UNDERTONE GUIDE
# ============================================================

with st.expander("💡 How can I check my undertone?"):

    st.write(
        """
        ### 1. Vein Test

        🟢 Green veins → Usually Warm

        🔵 Blue/Purple veins → Usually Cool

        🟢🔵 Mixture → Usually Neutral


        ### 2. Jewelry Test

        🟡 Gold looks better → Warm

        ⚪ Silver looks better → Cool

        🟡⚪ Both look good → Neutral


        ### 3. White Paper Test

        Check your skin next to a white paper
        in natural daylight.

        Yellow/Golden → Warm

        Pink/Rosy → Cool

        Neither clearly dominates → Neutral
        """
    )


# ============================================================
# BODY PROPORTION
# ============================================================

st.markdown("---")

st.header("📐 Body Proportion")


method = st.radio(
    "Choose your method:",
    [
        "📷 Photo Analysis",
        "✋ Manual Measurements"
    ],
    horizontal=True
)


# ============================================================
# PHOTO ANALYSIS
# ============================================================

if method == "📷 Photo Analysis":

    st.subheader(
        "📷 Upload or Capture a Full-Body Photo"
    )


    source = st.radio(
        "Select photo source:",
        [
            "Upload Photo",
            "Camera"
        ],
        horizontal=True
    )


    photo = None


    # --------------------------------------------------------
    # Upload
    # --------------------------------------------------------

    if source == "Upload Photo":

        photo = st.file_uploader(
            "Choose a photo",
            type=[
                "jpg",
                "jpeg",
                "png"
            ]
        )


    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    else:

        photo = st.camera_input(
            "Take Full-Body Photo"
        )


    # --------------------------------------------------------
    # Process photo
    # --------------------------------------------------------

    if photo is not None:

        try:

            image = Image.open(
                photo
            ).convert("RGB")


            image = prepare_image(
                image
            )


            st.image(
                image,
                caption="Your Photo",
                width=400
            )


            st.info(
                "Make sure your complete body is visible."
            )


            if st.button(
                "🔍 Analyze Body Proportion",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "🤖 Analyzing body proportion..."
                ):

                    analysis = analyze_body(
                        image
                    )


                st.session_state.body_result = analysis


        except Exception as e:

            st.error(
                "The photo could not be processed."
            )

            st.code(
                str(e)
            )


# ============================================================
# MANUAL MEASUREMENT
# ============================================================

else:

    st.subheader(
        "✋ Enter Your Measurements"
    )


    st.write(
        "Enter approximate measurements in centimeters."
    )


    col1, col2 = st.columns(2)


    with col1:

        shoulder = st.number_input(
            "Shoulder Width (cm)",
            min_value=1.0,
            max_value=200.0,
            value=40.0,
            step=0.5
        )


        waist = st.number_input(
            "Waist Measurement (cm)",
            min_value=1.0,
            max_value=200.0,
            value=70.0,
            step=0.5
        )


    with col2:

        hip = st.number_input(
            "Hip Measurement (cm)",
            min_value=1.0,
            max_value=200.0,
            value=90.0,
            step=0.5
        )


        height = st.number_input(
            "Height (cm)",
            min_value=50.0,
            max_value=250.0,
            value=165.0,
            step=0.5
        )


    if st.button(
        "📊 Calculate Body Proportion",
        type="primary",
        use_container_width=True
    ):

        analysis = manual_analysis(
            shoulder,
            waist,
            hip,
            height
        )


        st.session_state.body_result = analysis


# ============================================================
# RESULT
# ============================================================

result = st.session_state.body_result


if result is not None:

    st.markdown("---")

    st.header(
        "📊 Body Proportion Result"
    )


    if not result.get("success", False):

        st.error(
            "❌ " + result.get(
                "message",
                "Body analysis failed."
            )
        )


        st.info(
            """
            Try again with:

            • Complete body visible

            • Front-facing position

            • Good lighting

            • Arms slightly away from body

            • Camera at a reasonable distance

            • Avoid sitting or bending
            """
        )


    else:

        st.success(
            "✅ Body analysis completed!"
        )


        st.markdown(
            f"## 👗 {result['shape']}"
        )


        # ----------------------------------------------------
        # Automatic result
        # ----------------------------------------------------

        if "shoulder_width" in result:

            c1, c2, c3, c4 = st.columns(4)


            with c1:

                st.metric(
                    "Shoulder Ratio",
                    result["shoulder_width"]
                )


            with c2:

                st.metric(
                    "Hip Ratio",
                    result["hip_width"]
                )


            with c3:

                st.metric(
                    "Shoulder / Hip",
                    result["shoulder_hip_ratio"]
                )


            with c4:

                st.metric(
                    "Torso / Leg",
                    result["torso_leg_ratio"]
                )


        # ----------------------------------------------------
        # Manual result
        # ----------------------------------------------------

        else:

            c1, c2, c3, c4 = st.columns(4)


            with c1:

                st.metric(
                    "Shoulder",
                    f"{result['shoulder']} cm"
                )


            with c2:

                st.metric(
                    "Waist",
                    f"{result['waist']} cm"
                )


            with c3:

                st.metric(
                    "Hip",
                    f"{result['hip']} cm"
                )


            with c4:

                st.metric(
                    "Height",
                    f"{result['height']} cm"
                )


            st.write(
                f"**Shoulder/Hip Ratio:** "
                f"{result['shoulder_hip_ratio']}"
            )


            st.write(
                f"**Waist/Hip Ratio:** "
                f"{result['waist_hip_ratio']}"
            )


        # ====================================================
        # STYLING
        # ====================================================

        st.markdown("---")

        st.header(
            "👗 Recommended Styling"
        )


        shape = result["shape"]


        if shape == "Inverted Triangle":

            st.info(
                """
                **Inverted Triangle**

                • V-neck tops

                • A-line skirts

                • Wide-leg trousers

                • Flared bottoms

                • Avoid excessive shoulder volume

                • Add visual interest to the lower body
                """
            )


        elif shape == "Pear / Triangle":

            st.info(
                """
                **Pear / Triangle**

                • Statement tops

                • Boat-neck tops

                • Structured shoulders

                • A-line skirts

                • Straight-leg trousers

                • Add visual interest around the upper body
                """
            )


        elif shape == "Hourglass":

            st.info(
                """
                **Hourglass**

                • Fitted clothing

                • Wrap dresses

                • Waist-defining belts

                • High-waisted bottoms

                • Balanced necklines
                """
            )


        else:

            st.info(
                """
                **Rectangle / Balanced**

                • Structured jackets

                • Belts

                • Fitted clothing

                • Layered outfits

                • Experiment with different silhouettes
                """
            )


        # ====================================================
        # UNDERTONE COLORS
        # ====================================================

        st.subheader(
            "🎨 Recommended Colors"
        )


        if undertone == "Warm":

            st.success(
                """
                **Warm Undertone**

                Cream • Camel • Mustard • Olive • Rust

                Coral • Peach • Warm Brown • Gold
                """
            )


        elif undertone == "Cool":

            st.success(
                """
                **Cool Undertone**

                Navy • Royal Blue • Lavender • Emerald

                Berry • Cool Pink • Burgundy • Grey • Silver
                """
            )


        else:

            st.success(
                """
                **Neutral Undertone**

                Navy • Teal • Rose • Dusty Pink

                Emerald • Beige • Soft White • Grey

                You can experiment with both warm and cool colors.
                """
            )
                    # ====================================================
        # COLORS TO AVOID
        # ====================================================

        st.subheader(
            "🚫 Colors to Avoid"
        )

        if undertone == "Warm":

            st.warning(
                """
                **For Warm Undertones**

                Try to limit:

                • Icy Blue
                • Cool Lavender
                • Very Bright White
                • Cool Grey
                • Blue-based Pink

                These colors may make the skin appear less warm.
                """
            )

        elif undertone == "Cool":

            st.warning(
                """
                **For Cool Undertones**

                Try to limit:

                • Strong Orange
                • Mustard Yellow
                • Yellow-based Beige
                • Warm Brown
                • Very Warm Olive

                These colors may make the skin appear less balanced.
                """
            )

        else:

            st.warning(
                """
                **For Neutral Undertones**

                You have flexibility with both warm and cool colors.

                If a color looks too strong against your skin,
                try a softer or more muted version of that color.
                """
            )


        # ====================================================
        # SUITABLE JEWELRY
        # ====================================================

        st.subheader(
            "💎 Suitable Jewelry"
        )

        if undertone == "Warm":

            st.success(
                """
                **Warm Undertone Jewelry**

                ✨ Best choices:

                • Gold
                • Yellow Gold
                • Rose Gold
                • Bronze
                • Copper

                These metals can complement warm golden undertones.
                """
            )

        elif undertone == "Cool":

            st.success(
                """
                **Cool Undertone Jewelry**

                ✨ Best choices:

                • Silver
                • White Gold
                • Platinum
                • Rose Gold

                These metals can complement cool or rosy undertones.
                """
            )

        else:

            st.success(
                """
                **Neutral Undertone Jewelry**

                ✨ Best choices:

                • Gold
                • Silver
                • Rose Gold
                • White Gold
                • Mixed-metal jewelry

                Neutral undertones can work well with both
                warm and cool metals.
                """
            )


        # ====================================================
        # JEWELRY TO AVOID
        # ====================================================

        st.subheader(
            "🚫 Jewelry to Limit"
        )

        if undertone == "Warm":

            st.info(
                """
                **Warm Undertone**

                Silver and very cool-toned metals may be less
                flattering compared with warm metals such as gold.
                """
            )

        elif undertone == "Cool":

            st.info(
                """
                **Cool Undertone**

                Very yellow-toned gold and strongly warm metals
                may be less flattering compared with silver
                or white metals.
                """
            )

        else:

            st.info(
                """
                **Neutral Undertone**

                There are no strict jewelry restrictions.

                Experiment with gold, silver, rose gold and
                mixed-metal jewelry to find your preference.
                """
            )


        # ====================================================
        # PROFILE
        # ====================================================

        st.subheader(
            "👤 Your Style Profile"
        )


        c1, c2, c3, c4 = st.columns(4)


        with c1:

            st.write(
                f"💇 **Hair**\n\n{hair_color}"
            )


        with c2:

            st.write(
                f"👁️ **Eyes**\n\n{eye_color}"
            )


        with c3:

            st.write(
                f"🎨 **Skin**\n\n{skin_tone}"
            )


        with c4:

            st.write(
                f"✨ **Undertone**\n\n{undertone}"
            )


# ============================================================
# PHOTO GUIDELINES
# ============================================================

with st.expander(
    "📌 Tips for better body analysis"
):

    st.write(
        """
        1. Stand straight.

        2. Face the camera.

        3. Show your complete body.

        4. Keep your head and feet visible.

        5. Keep your arms slightly away from your body.

        6. Use good lighting.

        7. Stand approximately 2–3 meters away.

        8. Avoid sitting or bending.

        9. Fitted clothing gives better pose visibility.
        """
    )
    