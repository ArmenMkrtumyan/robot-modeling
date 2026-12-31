import { defineConfig } from 'vitepress'

const chapterRoot = '/projects/MasterPi/en/latest/docs/'
const chapters = [
  ['1.getting_ready', '1. Getting Ready', [
    ['1.1 Introduction to MasterPi', 'introduction'],
    ['1.2 Packing List', 'packing-list'],
    ['1.3 Introduction to Jetson Nano 4GB', 'jetson-nano'],
    ['1.4 Prepare the Jetson Image', 'jetson-image'],
    ['1.5 Robot Assembly', 'robot-assembly'],
    ['1.6 Charging and Power-On', 'power-on'],
    ['1.7 Remote Desktop and SSH', 'remote-access'],
    ['1.8 Adjust Pan-Tilt', 'adjust-pan-tilt'],
  ]],
  ['2.getting_started_with_play', '2. Quick User Experience', [
    ['2.1 Tools and Connection', 'tools-and-connection'],
    ['2.2 First Hardware Tests', 'first-hardware-tests'],
    ['2.3 Adjust Color Threshold', 'adjust-color-threshold'],
  ]],
  ['6.motion_control_course', '3. Mecanum Wheel Car Motion Control Course', [
    ['3.1 The Motion of Mecanum Wheels', 'mecanum-motion'],
    ['3.2 Move Forward', 'move-forward'],
    ['3.3 Turning', 'turning'],
    ['3.4 Lateral Movement', 'lateral-movement'],
    ['3.5 Oblique Movement', 'oblique-movement'],
    ['3.6 Drifting Movement', 'drifting-movement'],
  ]],
  ['7.basic_course_kinematics', '4. Robot Arm Inverse Kinematics Basic Course', [
    ['4.1 Establish the Arm Coordinate System', 'arm-coordinates'],
    ['4.2 Inverse Kinematics', 'inverse-kinematics'],
    ['4.3 Control Individual Servos', 'individual-servos'],
    ['4.4 Move the Robotic Arm', 'move-the-arm'],
  ]],
  ['9.ai_vision_project_course', '5. AI Vision Projects', [
    ['5.1 Single Color Recognition', 'single-color-recognition'],
    ['5.2 Color Recognition', 'color-recognition'],
    ['5.3 Color Sorting', 'color-sorting'],
    ['5.4 Target Position Recognition', 'target-position'],
    ['5.5 Target Tracking', 'target-tracking'],
    ['5.6 Line Following', 'line-following'],
    ['5.7 Face Recognition', 'face-recognition'],
    ['5.8 Obstacle Avoidance', 'obstacle-avoidance'],
  ]],
  ['10.upper_computer_action_editing_course', '6. PC Software Learning', [
    ['6.1 Start the PC Workflow', 'start-pc-workflow'],
    ['6.2 Call an Action Group', 'call-action-group'],
    ['6.3 Program an Action Group', 'program-action-group'],
    ['6.4 Combine Action Files', 'combine-action-files'],
  ]],
  ['11_network_configuration', '7. Jetson Nano Network Configuration', [
    ['7.1 Network Configuration Overview', 'network-overview'],
    ['7.2 Direct Connection Mode', 'direct-connection'],
    ['7.3 Connect in LAN Mode', 'lan-mode'],
  ]],
  ['12_resources_download', 'Appendix'],
  ['general_basic_courses', 'Basic Development Course'],
]

export default defineConfig({
  title: 'MasterPi · Jetson Nano',
  description: 'Local documentation for adapting the MasterPi robot to the original NVIDIA Jetson Nano 4GB.',
  lang: 'en',
  outDir: '../site',
  cleanUrls: false,
  head: [
    ['link', { rel: 'icon', href: '/assets/chip.svg', type: 'image/svg+xml' }],
  ],
  themeConfig: {
    logo: { src: '/assets/wordmark.svg', alt: 'MasterPi Jetson Nano Edition' },
    siteTitle: false,
    logoLink: chapterRoot + '1.getting_ready.html',
    nav: [{ text: 'Home', link: chapterRoot + '1.getting_ready' }],
    sidebar: chapters.map(([page, text, sections]) => {
      const link = chapterRoot + page
      return sections
        ? { text, link, collapsed: false, items: sections.map(([text, anchor]) => ({ text, link: link + '#' + anchor })) }
        : { text, link }
    }),
    outline: { level: 2, label: 'On this page' },
    search: { provider: 'local' },
    docFooter: { prev: 'Previous page', next: 'Next page' },
    returnToTopLabel: 'Return to top',
  },
})
